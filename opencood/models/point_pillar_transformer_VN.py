"""
V2X-ViT with a variance network (thesis methods "VN beta-NLL" and
"VN Energy Score").

Same as point_pillar_transformer.py (V2X-ViT transformer fusion) plus
``reg_var_head``; see sub_modules/var_head.py.

Output: {'psm': [B, A, H, W], 'rm': [B, 7A, H, W], 'rm_logvar': [B, 7A, H, W]}.
"""
import torch

from opencood.models.point_pillar_transformer import PointPillarTransformer
from opencood.models.sub_modules.fuse_utils import regroup
from opencood.models.sub_modules.var_head import build_var_head


class PointPillarTransformerVN(PointPillarTransformer):

    def __init__(self, args):
        super().__init__(args)
        self.reg_var_head = build_var_head(128 * 2, args['anchor_number'],
                                           frozen=args['backbone_fix'])

    def forward(self, data_dict):
        record_len = data_dict['record_len']
        # B, max_cav, 3 (time delay, velocity, infra flag), 1, 1
        prior_encoding = data_dict['prior_encoding'].unsqueeze(-1).unsqueeze(-1)

        batch_dict = {'voxel_features': data_dict['processed_lidar']['voxel_features'],
                      'voxel_coords': data_dict['processed_lidar']['voxel_coords'],
                      'voxel_num_points': data_dict['processed_lidar']['voxel_num_points'],
                      'record_len': record_len}
        batch_dict = self.pillar_vfe(batch_dict)
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        spatial_features_2d = batch_dict['spatial_features_2d']
        if self.shrink_flag:
            spatial_features_2d = self.shrink_conv(spatial_features_2d)
        if self.compression:
            spatial_features_2d = self.naive_compressor(spatial_features_2d)

        # N, C, H, W -> B, L, C, H, W, then add the prior encoding as channels
        regroup_feature, mask = regroup(spatial_features_2d, record_len,
                                        self.max_cav)
        prior_encoding = prior_encoding.repeat(1, 1, 1,
                                               regroup_feature.shape[3],
                                               regroup_feature.shape[4])
        regroup_feature = torch.cat([regroup_feature, prior_encoding], dim=2)

        # b l c h w -> b l h w c -> fusion -> b c h w
        regroup_feature = regroup_feature.permute(0, 1, 3, 4, 2)
        fused_feature = self.fusion_net(regroup_feature, mask,
                                        data_dict['spatial_correction_matrix'])
        fused_feature = fused_feature.permute(0, 3, 1, 2)

        return {'psm': self.cls_head(fused_feature),
                'rm': self.reg_head(fused_feature),
                'rm_logvar': self.reg_var_head(fused_feature)}
