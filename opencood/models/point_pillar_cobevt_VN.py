"""
CoBEVT with a variance network (thesis methods "VN beta-NLL" and
"VN Energy Score").

Same as point_pillar_cobevt.py plus ``reg_var_head``; see
sub_modules/var_head.py.

Output: {'psm': [B, A, H, W], 'rm': [B, 7A, H, W], 'rm_logvar': [B, 7A, H, W]}.
"""
from opencood.models.point_pillar_cobevt import PointPillarCoBEVT
from opencood.models.sub_modules.var_head import build_var_head


class PointPillarCoBEVTVN(PointPillarCoBEVT):

    def __init__(self, args):
        super().__init__(args)
        self.reg_var_head = build_var_head(128 * 2, args['anchor_number'],
                                           frozen=args['backbone_fix'])

    def forward(self, data_dict):
        fused_feature = self.fused_feature(data_dict)
        return {'psm': self.cls_head(fused_feature),
                'rm': self.reg_head(fused_feature),
                'rm_logvar': self.reg_var_head(fused_feature)}
