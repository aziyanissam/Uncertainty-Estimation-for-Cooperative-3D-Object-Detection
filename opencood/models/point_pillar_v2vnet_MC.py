"""
V2VNet with MC-dropout (thesis method "MC-dropout").

The model in short:
  LiDAR points -> PillarVFE (features of small vertical columns, "pillars")
  -> PointPillarScatter (pillars -> 2-D bird's-eye-view (BEV) image)
  -> 2-D CNN backbone -> fusion of the vehicles -> 1x1-conv heads
  (cls_head: one score per anchor, reg_head: 7 box values per anchor).
Fusion: V2VNet message passing between the vehicles with a ConvGRU.

Only change from the normal V2VNet: one extra dropout layer, ``mc_dropout``,
on the fused BEV feature just before cls_head / reg_head (rate
``mc_dropout_p`` in the config, default 0.2). The model is
trained with it from the start. At test time opencood/tools/inference_mc.py
switches ONLY this layer on and runs the model T times; how much the T
results differ is the model (epistemic) uncertainty.

Output: {'psm': [B, A, H, W] class logits, 'rm': [B, 7A, H, W] box values}.
"""
import torch
import torch.nn as nn

from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.fuse_utils import regroup
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.sub_modules.v2v_fuse import V2VNetFusion


class PointPillarV2VNetMC(nn.Module):
    """
    PointPillarV2VNet (point_pillar_v2vnet.py) plus one dropout layer on the
    fused BEV feature, just before the heads.

    The same class works for both tests: with plain inference.py the model
    is in eval mode, dropout does nothing, and the result is a normal
    deterministic run; with inference_mc.py the dropout layer is switched on
    (enable_mc_dropout) to get MC-dropout. F-Cooper MC and V2X-ViT MC work
    the same way.
    """
    def __init__(self, args):
        super(PointPillarV2VNetMC, self).__init__()

        self.max_cav = args['max_cav']
        # Pillar feature encoder
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        # optional layer that makes the feature map smaller (faster)
        self.shrink_flag = False
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        self.compression = False

        if args['compression'] > 0:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])

        self.fusion_net = V2VNetFusion(args['v2vfusion'])

        # Default rate 0.2: in the F-Cooper tests 0.2 gave the best balance
        # of accuracy and uncertainty. Set mc_dropout_p in the config to
        # change it.
        # MC-dropout layer: the ONLY dropout used for uncertainty; kept on at
        # test time by inference_mc.enable_mc_dropout().
        self.mc_dropout = nn.Dropout(p=args.get('mc_dropout_p', 0.2))

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)

        if args['backbone_fix']:
            self.backbone_fix()

    def backbone_fix(self):
        """
        Freeze the backbone and head weights (used for fine-tuning).
        """
        for p in self.pillar_vfe.parameters():
            p.requires_grad = False

        for p in self.scatter.parameters():
            p.requires_grad = False

        for p in self.backbone.parameters():
            p.requires_grad = False

        if self.compression:
            for p in self.naive_compressor.parameters():
                p.requires_grad = False
        if self.shrink_flag:
            for p in self.shrink_conv.parameters():
                p.requires_grad = False

        for p in self.cls_head.parameters():
            p.requires_grad = False
        for p in self.reg_head.parameters():
            p.requires_grad = False

    def unpad_prior_encoding(self, x, record_len):
        # remove padded zeros to form tensor with shape (N, 3)
        # x: (B, L, 3); record_len: (B)
        B = x.shape[0]
        out = []
        for i in range(B):
            # (valid_len, 3)
            out.append(x[i, :record_len[i], :])
        out = torch.cat(out, dim=0)
        # (N, 3)
        return out

    def forward(self, data_dict):
        """
        Run the detector on one batch.

        Parameters
        ----------
        data_dict : dict
            The "ego" part of an OpenCOOD batch: processed_lidar
            (voxel_features, voxel_coords, voxel_num_points), record_len
            (number of vehicles per sample) and the pose inputs.

        Returns
        -------
        dict with 'psm' and 'rm'. mc_dropout is only active when the layer
        is in train mode (during training, or switched on by inference_mc.py).
        """
        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']
        spatial_correction_matrix = data_dict['spatial_correction_matrix']
        pairwise_t_matrix = data_dict['pairwise_t_matrix']
        prior_encoding = data_dict['prior_encoding']
        prior_encoding = self.unpad_prior_encoding(prior_encoding, record_len)

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        # n, 4 -> n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # n, c -> N, C, H, W
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']
        # make the feature map smaller to save memory
        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        # optional feature compression
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)
        fused_feature = self.fusion_net(spatial_features_2d,
                                        record_len,
                                        pairwise_t_matrix,
                                        prior_encoding)

        # MC-Dropout sampling point. In eval() mode (plain baseline run via
        # inference.py) this is an identity op. In train() mode for just
        # this layer (inference_mc.py's enable_mc_dropout()) it randomly
        # zeroes channels on every forward pass, which is what makes the K
        # stochastic passes in inference_mc.py disagree with each other.
        # Element-wise dropout on the fused feature (the only change vs. baseline).
        fused_feature = self.mc_dropout(fused_feature)

        psm = self.cls_head(fused_feature)
        rm = self.reg_head(fused_feature)

        output_dict = {'psm': psm,
                       'rm': rm}

        return output_dict
