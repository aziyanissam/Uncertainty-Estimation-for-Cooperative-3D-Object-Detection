"""
Variance head shared by the variance-network (VN) models.

A VN model is the normal detector plus one extra 1x1 conv, ``reg_var_head``,
next to ``reg_head``. For each of the 7 box values of every anchor it predicts
a log-variance s = log(sigma^2), i.e. how noisy that value is (aleatoric
uncertainty). The output ``rm_logvar`` has the same layout as ``rm``
(channel = anchor * 7 + box value).

The weights start at 0 and the bias at -2, so at the start every variance is
exp(-2) ~ 0.14 and early training is stable. The log-variance is not clamped
here; the loss and the test scripts do that.

The VN models are trained with point_pillar_VN_loss_NLL.py (beta-NLL) or
point_pillar_VN_loss_ES.py (Energy Score) and tested with
opencood/tools/inference_vn.py.
"""
import torch.nn as nn


def build_var_head(in_channels, anchor_number, frozen=False):
    """1x1 conv giving 7 log-variances per anchor (weights 0, bias -2)."""
    head = nn.Conv2d(in_channels, 7 * anchor_number, kernel_size=1)
    nn.init.constant_(head.weight, 0.0)
    nn.init.constant_(head.bias, -2.0)
    if frozen:
        head.requires_grad_(False)
    return head
