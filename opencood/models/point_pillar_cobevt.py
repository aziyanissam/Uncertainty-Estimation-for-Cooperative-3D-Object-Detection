"""
Normal CoBEVT detector (LiDAR only, PointPillar backbone).

The model in short:
  LiDAR points -> PillarVFE (features of small vertical columns, "pillars")
  -> PointPillarScatter (pillars -> 2-D bird's-eye-view (BEV) image)
  -> 2-D CNN backbone -> fusion of the vehicles -> 1x1-conv heads
  (cls_head: one score per anchor, reg_head: 7 box values per anchor).
Fusion: CoBEVT's swap-attention (FAX) layers mix the BEV features of the
vehicles (SwapFusionEncoder).

Output: {'psm': [B, A, H, W] class logits, 'rm': [B, 7A, H, W] box values}.
"""
import torch.nn as nn
from einops import repeat

from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.sub_modules.swap_fusion_modules import SwapFusionEncoder
from opencood.models.sub_modules.fuse_utils import regroup


class PointPillarCoBEVT(nn.Module):

    def __init__(self, args):
        super(PointPillarCoBEVT, self).__init__()

        self.max_cav = args['max_cav']
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)

        # optional layer that makes the feature map smaller (faster)
        self.shrink_flag = 'shrink_header' in args
        if self.shrink_flag:
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        self.compression = args['compression'] > 0
        if self.compression:
            self.naive_compressor = NaiveCompressor(256, args['compression'])

        self.fusion_net = SwapFusionEncoder(args['fax_fusion'])

        self.cls_head = nn.Conv2d(128 * 2, args['anchor_number'],
                                  kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 2, 7 * args['anchor_number'],
                                  kernel_size=1)

        if args['backbone_fix']:
            self.backbone_fix()

    def backbone_fix(self):
        """Freeze the backbone and head weights (used for fine-tuning)."""
        modules = [self.pillar_vfe, self.scatter, self.backbone,
                   self.cls_head, self.reg_head]
        if self.compression:
            modules.append(self.naive_compressor)
        if self.shrink_flag:
            modules.append(self.shrink_conv)
        for module in modules:
            module.requires_grad_(False)

    def fused_feature(self, data_dict):
        """Run everything before the heads; returns the fused BEV map [B, C, H, W]."""
        record_len = data_dict['record_len']
        batch_dict = {'voxel_features': data_dict['processed_lidar']['voxel_features'],
                      'voxel_coords': data_dict['processed_lidar']['voxel_coords'],
                      'voxel_num_points': data_dict['processed_lidar']['voxel_num_points'],
                      'record_len': record_len}
        batch_dict = self.pillar_vfe(batch_dict)   # n, 4 -> n, c
        batch_dict = self.scatter(batch_dict)      # n, c -> N, C, H, W
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']
        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)

        # N, C, H, W -> B, L, C, H, W and a matching mask of real vehicles
        regroup_feature, mask = regroup(spatial_features_2d, record_len,
                                        self.max_cav)
        com_mask = mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
        com_mask = repeat(com_mask,
                          'b h w c l -> b (h new_h) (w new_w) c l',
                          new_h=regroup_feature.shape[3],
                          new_w=regroup_feature.shape[4])

        return self.fusion_net(regroup_feature, com_mask)

    def forward(self, data_dict):
        fused_feature = self.fused_feature(data_dict)
        return {'psm': self.cls_head(fused_feature),
                'rm': self.reg_head(fused_feature)}
