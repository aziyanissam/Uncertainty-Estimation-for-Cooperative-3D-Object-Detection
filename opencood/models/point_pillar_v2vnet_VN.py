"""
V2VNet with a variance network (thesis methods "VN beta-NLL" and
"VN Energy Score").

The model in short:
  LiDAR points -> PillarVFE (features of small vertical columns, "pillars")
  -> PointPillarScatter (pillars -> 2-D bird's-eye-view (BEV) image)
  -> 2-D CNN backbone -> fusion of the vehicles -> 1x1-conv heads
  (cls_head: one score per anchor, reg_head: 7 box values per anchor).
Fusion: V2VNet message passing between the vehicles with a ConvGRU.

Only change from the normal V2VNet: one extra 1x1-conv head,
``reg_var_head``, next to reg_head. For each of the 7 box values of every
anchor it predicts a log-variance s = log(sigma^2), i.e. how noisy that value
is (aleatoric uncertainty). Its weights start at 0 and its bias at -2, so at
the start every variance is exp(-2) ~ 0.14. It is trained by
point_pillar_VN_loss_NLL.py (beta-NLL) or point_pillar_VN_loss_ES.py
(Energy Score) and used at test time by opencood/tools/inference_vn.py.

Output: {'psm': [B, A, H, W], 'rm': [B, 7A, H, W],
          'rm_logvar': [B, 7A, H, W]  (same layout as rm)}.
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


class PointPillarV2VNetVN(nn.Module):
    """
    PointPillarV2VNet plus one extra head, reg_var_head, that predicts a
    log-variance for each of the 7 box values (x, y, z, h, w, l, yaw). Same
    head design as point_pillar_fcooper_VN.py (weights 0, bias -2 at the
    start). Train it with point_pillar_VN_loss_NLL.py or
    point_pillar_VN_loss_ES.py.
    """
    def __init__(self, args):
        super(PointPillarV2VNetVN, self).__init__()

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

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)
        self.reg_var_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                      kernel_size=1)

        # Start with a constant log-variance of -2 (sigma^2 ~ 0.14) for every
        # anchor, so early training is stable.
        nn.init.constant_(self.reg_var_head.weight, 0.0)
        nn.init.constant_(self.reg_var_head.bias, -2.0)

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
        for p in self.reg_var_head.parameters():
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
        dict with 'psm', 'rm' and 'rm_logvar'. The log-variance is not
        limited here; the loss and the test scripts apply the limits.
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

        psm = self.cls_head(fused_feature)
        rm = self.reg_head(fused_feature)
        # Log-variance per box parameter (same layout as rm: channel = a*7 + d).
        rm_logvar = self.reg_var_head(fused_feature)

        output_dict = {'psm': psm, 'rm': rm, 'rm_logvar': rm_logvar}

        return output_dict
