"""
Variance-network loss with a (beta-)Gaussian NLL on the box variance.

Loss core_method ``point_pillar_VN_loss_NLL``. The class and box-mean parts
are the baseline PointPillar loss; see point_pillar_VN_loss_base.py.

Extra setting (loss.args in the yaml):
    beta_nll    beta of beta-NLL (0 = plain NLL; thesis: 0.5)
"""
import torch
import torch.nn as nn

from opencood.loss.point_pillar_VN_loss_base import PointPillarVNLossBase


class GaussianNLLRegLoss(nn.Module):
    """
    Gaussian NLL with one variance per box value (constant left out):

        L = 0.5 * exp(-s) * diff^2 + 0.5 * s,   s = log(variance)

    L is smallest when exp(s) = diff^2, so the model learns a variance that
    matches its squared error.

    beta > 0 gives beta-NLL (Seitzer et al., ICLR 2022): each element is
    multiplied by variance^beta (no gradient through this factor). Without it,
    anchors with a very small variance get huge gradients from exp(-s) and
    training becomes unstable. The best variance stays the same.
    """

    def __init__(self, logvar_min=-7.0, logvar_max=7.0, beta=0.0):
        super().__init__()
        self.logvar_min = logvar_min
        self.logvar_max = logvar_max
        self.beta = beta

    def forward(self, input, target, logvar, weights=None):
        """
        input, target, logvar : (B, #anchors, 7)
        weights : (B, #anchors) anchor weights, or None

        Returns the (B, #anchors, 7) loss per element (not summed).
        """
        target = torch.where(torch.isnan(target), input, target)  # ignore nan targets
        diff = input - target

        # Same limits are used at test time.
        logvar = torch.clamp(logvar, self.logvar_min, self.logvar_max)
        loss = 0.5 * torch.exp(-logvar) * diff ** 2 + 0.5 * logvar

        if self.beta > 0:
            loss = loss * torch.exp(self.beta * logvar).detach()
        if weights is not None:
            loss *= weights.unsqueeze(-1)
        return loss


class PointPillarVNLossNLL(PointPillarVNLossBase):
    """Baseline PointPillar loss + beta-NLL on ``rm_logvar``."""

    def __init__(self, args):
        nll = GaussianNLLRegLoss(logvar_min=args.get('log_var_min', -7.0),
                                 logvar_max=args.get('log_var_max', 7.0),
                                 beta=args.get('beta_nll', 0.0))
        super().__init__(args, nll)
