"""
Variance-network loss with the Energy Score (ES) on the box variance.

Loss core_method ``point_pillar_VN_loss_ES``. The class and box-mean parts
are the baseline PointPillar loss; see point_pillar_VN_loss_base.py.

The network predicts a mean and a log-variance for each of the 7 box values.
From them we draw S boxes (default 32)

    sample = mean + std * noise,   noise ~ N(0, 1)

and compute

    ES = E||X - y|| - 0.5 * E||X - X'||

The first part pulls the samples towards the ground truth, the second part
keeps them spread out. Together they give a variance that fits the error.
The variance lives in the encoded box space (not metres or radians), and the
7 values are treated as independent Gaussians.

Extra setting (loss.args in the yaml):
    energy_num_samples    number of samples S (default 32, must be >= 2)

Reference: Harakeh & Waslander, "Estimating and Evaluating Regression
Predictive Uncertainty in Deep Object Detectors", ICLR 2021
(https://arxiv.org/abs/2101.05036, code: https://github.com/asharakeh/probdet).
"""
import torch
import torch.nn as nn

from opencood.loss.point_pillar_VN_loss_base import PointPillarVNLossBase


class EnergyScoreLoss(nn.Module):
    """
    Energy Score of a Gaussian with mean = input and variance = exp(logvar).

    With S samples X_s:
        part 1 = 1 / S        * sum over s      of ||X_s - y||
        part 2 = 1 / (S(S-1)) * sum over s != t of ||X_s - X_t||
    ||.|| is the length of the 7-value vector, so there is one score per box.
    """

    def __init__(self, num_samples=32, logvar_min=-7.0, logvar_max=7.0):
        super().__init__()
        self.num_samples = num_samples
        self.logvar_min = logvar_min
        self.logvar_max = logvar_max

    def forward(self, input, target, logvar, weights=None):
        """
        Returns a (B, #anchors) loss. With weights, the score is only computed
        on anchors with weight > 0 (the positives). This keeps the S x S part
        cheap.
        """
        target = torch.where(torch.isnan(target), input, target)

        if weights is None:
            return self.energy_score(input, target, logvar)

        mask = weights > 0
        loss = input.new_zeros(weights.shape)
        if mask.any():
            loss[mask] = self.energy_score(input[mask], target[mask],
                                           logvar[mask]) * weights[mask]
        return loss

    def energy_score(self, input, target, logvar):
        """input, target, logvar: (..., 7). Returns one score per box, shape (...)."""
        logvar = torch.clamp(logvar, self.logvar_min, self.logvar_max)
        sigma = torch.sqrt(torch.exp(logvar) + 1e-6)

        # (S, ..., 7) samples
        eps = torch.randn(self.num_samples, *input.shape, device=input.device)
        samples = input.unsqueeze(0) + sigma.unsqueeze(0) * eps

        term1 = (samples - target.unsqueeze(0)).norm(dim=-1).mean(dim=0)

        # Mean distance between different samples only. The S pairs s == t
        # have distance 0 and would push the std too small.
        S = samples.shape[0]
        pair_dist = (samples.unsqueeze(0) - samples.unsqueeze(1)).norm(dim=-1)
        term2 = pair_dist.sum(dim=(0, 1)) / (S * (S - 1))

        return term1 - 0.5 * term2


class PointPillarVNLossES(PointPillarVNLossBase):
    """Baseline PointPillar loss + Energy Score on ``rm_logvar``."""

    def __init__(self, args):
        es = EnergyScoreLoss(num_samples=args.get('energy_num_samples', 32),
                             logvar_min=args.get('log_var_min', -7.0),
                             logvar_max=args.get('log_var_max', 7.0))
        super().__init__(args, es)
