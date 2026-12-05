"""
Regression calibration metrics: regression ECE and NLL.

Only positive anchors (anchors matched to a ground-truth box) are used, before
the score threshold and NMS, so every method is scored on the same anchors.
Each anchor has 7 encoded box values [x, y, z, h, w, l, yaw] with a predicted
mean and variance, treated as independent Gaussians.

Regression ECE
    PIT = Phi(residual / std), Phi = standard normal CDF. For a calibrated
    model, a fraction p of the PIT values is <= p. We check this at the levels
    0.05, 0.15, ..., 0.95 and average |observed - p| over the levels and the
    7 box values (Kuleshov et al. 2018, Feng et al. 2019). Lower is better.

NLL
    0.5 * (log(2 pi var) + residual^2 / var), summed over the 7 values and
    averaged over the positive anchors. Lower is better; can be negative.

The residual is target - mean, except for yaw where it is sin(target - mean),
the same sin trick as in the training loss (a 180 degree flip counts as no
error). So the yaw NLL is only an approximation.

Only counts and sums are kept between batches, so memory does not grow with
the size of the test set.
"""
import math

import numpy as np
import torch


BOX_DIM = 7


class RegressionCalibrationAccumulator:
    """
    Collects regression ECE and NLL over all test batches.

    n_reg_levels : number of PIT levels for the ECE (10 -> 0.05, ..., 0.95)
    eps          : smallest allowed variance (avoids log(0) and division by 0)
    """

    def __init__(self, n_reg_levels=10, eps=1e-8):
        self.n_reg_levels = n_reg_levels
        self.eps = eps
        self.reg_levels = (np.arange(n_reg_levels) + 0.5) / n_reg_levels
        self.reg_below = np.zeros((BOX_DIM, n_reg_levels), dtype=np.int64)
        self.reg_count = np.zeros(BOX_DIM, dtype=np.int64)
        self.nll_sum = 0.0
        self.nll_count = 0

    @torch.no_grad()
    def update(self, reg_mean, reg_var, batch_data):
        """
        Add one batch.

        reg_mean, reg_var : [B, 7A, H, W] encoded box mean and variance (the
            variance itself, not std or log-variance). Channel a*7 + d is box
            value d of anchor a.
        batch_data : batch_data['ego']['label_dict'] has pos_equal_one
            [B, H, W, A] and targets [B, H, W, 7A].

        Batches without positive anchors change nothing. Non-finite values or
        negative variances on positive anchors raise an error.
        """
        b, c, h, w = reg_mean.shape
        labels = batch_data['ego']['label_dict']
        mask = labels['pos_equal_one'].to(reg_mean.device) > 0
        if not mask.any():
            return

        def positives(x):
            # [B, H, W, 7A] -> [N_positive, 7]
            return x.reshape(b, h, w, c // BOX_DIM, BOX_DIM)[mask].double()

        mu = positives(reg_mean.permute(0, 2, 3, 1))
        var = positives(reg_var.to(reg_mean.device).permute(0, 2, 3, 1))
        target = positives(labels['targets'].to(reg_mean.device))
        if not all(torch.isfinite(t).all() for t in (mu, var, target)):
            raise ValueError('Nonfinite regression values on positive anchors.')
        if (var < 0).any():
            raise ValueError('Predictive variances must be nonnegative.')
        var = var.clamp_min(self.eps)

        residual = target - mu
        residual[:, -1] = torch.sin(residual[:, -1])

        pit = 0.5 * (1.0 + torch.erf(residual / torch.sqrt(var) / math.sqrt(2.0)))
        nll = 0.5 * (math.log(2.0 * math.pi) + torch.log(var)
                     + residual.square() / var)
        nll = nll.sum(dim=1)
        if not torch.isfinite(nll).all():
            raise ValueError('Nonfinite NLL on positive anchors.')

        levels = torch.as_tensor(self.reg_levels, dtype=pit.dtype, device=pit.device)
        below = torch.stack([(pit <= p).sum(dim=0) for p in levels], dim=1)
        self.reg_below += below.cpu().numpy()
        self.reg_count += pit.shape[0]
        self.nll_sum += nll.sum().item()
        self.nll_count += nll.numel()

    def summary(self):
        """{'regression_ece', 'nll'} over everything added so far (NaN if empty)."""
        valid = self.reg_count > 0
        if valid.any():
            empirical = self.reg_below[valid] / self.reg_count[valid, None]
            reg_ece = float(np.abs(empirical - self.reg_levels).mean())
        else:
            reg_ece = float('nan')
        nll = self.nll_sum / self.nll_count if self.nll_count else float('nan')
        return {'regression_ece': reg_ece, 'nll': float(nll)}
