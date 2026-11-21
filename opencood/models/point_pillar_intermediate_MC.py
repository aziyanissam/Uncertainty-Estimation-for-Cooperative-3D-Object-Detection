"""
AttFuse with MC-dropout (thesis method "MC-dropout").

The model in short:
  LiDAR points -> PillarVFE (features of small vertical columns, "pillars")
  -> PointPillarScatter (pillars -> 2-D bird's-eye-view (BEV) image)
  -> 2-D CNN backbone -> fusion of the vehicles -> 1x1-conv heads
  (cls_head: one score per anchor, reg_head: 7 box values per anchor).
Fusion: self-attention over the vehicles at every BEV cell, inside the AttBEVBackbone.

Only change from the normal AttFuse: one extra dropout layer, ``mc_dropout``,
on the fused BEV feature just before cls_head / reg_head (rate
``mc_dropout_p`` in the config; the thesis uses 0.2 and 0.7). The model is
trained with it from the start. At test time opencood/tools/inference_mc.py
switches ONLY this layer on and runs the model T times; how much the T
results differ is the model (epistemic) uncertainty.

Output: {'psm': [B, A, H, W] class logits, 'rm': [B, 7A, H, W] box values}.
"""
import torch
import torch.nn as nn


from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.att_bev_backbone import AttBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv


class PointPillarIntermediateMC(nn.Module):
    """AttFuse with one MC-dropout layer on the fused feature before the heads
    (same design as point_pillar_fcooper_MC / point_pillar_cobevt_MC)."""
    def __init__(self, args):
        super(PointPillarIntermediateMC, self).__init__()

        # Pillar feature encoder
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = AttBEVBackbone(args['base_bev_backbone'], 64)

        # MC-dropout layer: the ONLY dropout used for uncertainty; kept on at
        # test time by inference_mc.enable_mc_dropout().
        self.mc_dropout = nn.Dropout(
            p=args.get('mc_dropout_p', 0.2)
        )

        self.cls_head = nn.Conv2d(128 * 3, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 3, 7 * args['anchor_number'],
                                  kernel_size=1)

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

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}

        batch_dict = self.pillar_vfe(batch_dict)
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']
        # Element-wise dropout on the fused feature (the only change vs. baseline).
        spatial_features_2d = self.mc_dropout(spatial_features_2d)

        psm = self.cls_head(spatial_features_2d)
        rm = self.reg_head(spatial_features_2d)

        output_dict = {'psm': psm,
                       'rm': rm}

        return output_dict
