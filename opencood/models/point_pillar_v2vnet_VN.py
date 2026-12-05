"""
V2VNet with a variance network (thesis methods "VN beta-NLL" and
"VN Energy Score").

Same as point_pillar_v2vnet.py (message passing between the vehicles with a
ConvGRU) plus ``reg_var_head``; see sub_modules/var_head.py.

Output: {'psm': [B, A, H, W], 'rm': [B, 7A, H, W], 'rm_logvar': [B, 7A, H, W]}.
"""
from opencood.models.point_pillar_v2vnet import PointPillarV2VNet
from opencood.models.sub_modules.var_head import build_var_head


class PointPillarV2VNetVN(PointPillarV2VNet):

    def __init__(self, args):
        super().__init__(args)
        self.reg_var_head = build_var_head(128 * 2, args['anchor_number'],
                                           frozen=args['backbone_fix'])

    def forward(self, data_dict):
        record_len = data_dict['record_len']
        prior_encoding = self.unpad_prior_encoding(data_dict['prior_encoding'],
                                                   record_len)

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

        fused_feature = self.fusion_net(spatial_features_2d, record_len,
                                        data_dict['pairwise_t_matrix'],
                                        prior_encoding)

        return {'psm': self.cls_head(fused_feature),
                'rm': self.reg_head(fused_feature),
                'rm_logvar': self.reg_var_head(fused_feature)}
