"""
AttFuse with a variance network (thesis methods "VN beta-NLL" and
"VN Energy Score").

The model in short:
  LiDAR points -> PillarVFE (features of small vertical columns, "pillars")
  -> PointPillarScatter (pillars -> 2-D bird's-eye-view (BEV) image)
  -> 2-D CNN backbone -> fusion of the vehicles -> 1x1-conv heads
  (cls_head: one score per anchor, reg_head: 7 box values per anchor).
Fusion: self-attention over the vehicles at every BEV cell, inside the AttBEVBackbone.

Only change from the normal AttFuse: one extra 1x1-conv head,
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
from opencood.models.sub_modules.att_bev_backbone import AttBEVBackbone


class PointPillarIntermediateVN(nn.Module):
    """PointPillar AttFuse with a variance head (one variance per anchor and box value)."""

    def __init__(self, args):
        super(PointPillarIntermediateVN, self).__init__()

        self.pillar_vfe = PillarVFE(
            args['pillar_vfe'],
            num_point_features=4,
            voxel_size=args['voxel_size'],
            point_cloud_range=args['lidar_range']
        )
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = AttBEVBackbone(args['base_bev_backbone'], 64)

        # AttBEVBackbone gives 128 * 3 channels (3 scales, upsampled and joined).
        head_channels = 128 * 3
        self.cls_head = nn.Conv2d(
            head_channels,
            args['anchor_number'],
            kernel_size=1
        )
        self.reg_head = nn.Conv2d(
            head_channels,
            7 * args['anchor_number'],
            kernel_size=1
        )

        # Variance head: one log-variance s = log(sigma^2) per box value.
        self.reg_var_head = nn.Conv2d(
            head_channels,
            7 * args['anchor_number'],
            kernel_size=1
        )

                # Start with a constant log-variance of -2 (sigma^2 ~ 0.14) for every
        # anchor, so early training is stable.
        nn.init.constant_(self.reg_var_head.weight, 0.0)
        nn.init.constant_(self.reg_var_head.bias, -2.0)

        # Optional (detach_var_input): give the variance head a detached copy
        # of the features, so its loss cannot change the shared backbone.
        # Default: off.
        self.detach_var_input = args.get('detach_var_input', False)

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

        batch_dict = {
            'voxel_features': voxel_features,
            'voxel_coords': voxel_coords,
            'voxel_num_points': voxel_num_points,
            'record_len': record_len
        }

        batch_dict = self.pillar_vfe(batch_dict)
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']

        psm = self.cls_head(spatial_features_2d)
        rm = self.reg_head(spatial_features_2d)
        var_input = spatial_features_2d.detach() if self.detach_var_input else spatial_features_2d
        # Log-variance per box parameter (same layout as rm: channel = a*7 + d).
        rm_logvar = self.reg_var_head(var_input)

        output_dict = {
            'psm': psm,
            'rm': rm,
            'rm_logvar': rm_logvar
        }

        return output_dict