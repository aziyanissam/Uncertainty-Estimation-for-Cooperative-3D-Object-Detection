"""
AttFuse with a variance network (thesis methods "VN beta-NLL" and
"VN Energy Score").

Same as point_pillar_intermediate.py (self-attention over the vehicles inside
AttBEVBackbone) plus ``reg_var_head``; see sub_modules/var_head.py.

Output: {'psm': [B, A, H, W], 'rm': [B, 7A, H, W], 'rm_logvar': [B, 7A, H, W]}.
"""
from opencood.models.point_pillar_intermediate import PointPillarIntermediate
from opencood.models.sub_modules.var_head import build_var_head


class PointPillarIntermediateVN(PointPillarIntermediate):

    def __init__(self, args):
        super().__init__(args)
        # AttBEVBackbone gives 128 * 3 channels (3 scales joined)
        self.reg_var_head = build_var_head(128 * 3, args['anchor_number'])

    def forward(self, data_dict):
        batch_dict = {'voxel_features': data_dict['processed_lidar']['voxel_features'],
                      'voxel_coords': data_dict['processed_lidar']['voxel_coords'],
                      'voxel_num_points': data_dict['processed_lidar']['voxel_num_points'],
                      'record_len': data_dict['record_len']}
        batch_dict = self.pillar_vfe(batch_dict)
        batch_dict = self.scatter(batch_dict)
        batch_dict = self.backbone(batch_dict)

        features = batch_dict['spatial_features_2d']

        return {'psm': self.cls_head(features),
                'rm': self.reg_head(features),
                'rm_logvar': self.reg_var_head(features)}
