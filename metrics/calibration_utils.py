"""
Two numbers that say how good the predicted box variance is:
regression ECE and NLL.

Both use the same data: every positive anchor (pos_equal_one = anchor that
matches a ground-truth box) and its 7 encoded box values
[x, y, z, h, w, l, sin(dyaw)]. For each value the method gives a mean and a
variance, and we treat the prediction as a Gaussian N(mean, variance).

Regression ECE (Feng et al., 2019, "Can We Trust You? ...")
  If the variance is right, the true value should fall below the 10 %
  quantile of the Gaussian in 10 % of the cases, below the 50 % quantile
  in 50 % of the cases, and so on. We check this for 10 levels
  p = 0.05, 0.15, ..., 0.95 and take the mean gap |measured - p|.
  This is done for each of the 7 box values; the result is the mean of
  the 7 numbers. 0 = perfect, about 0.5 = worst.

  Example: if 30 % of the true values fall below the 5 % quantile, the
  variance is too small (the model is over-confident), and the ECE is
  large.

  (Technically: we compute the "PIT value" Phi((y - mean) / std) for each
  value and check that these PIT values are uniform on [0, 1].)

NLL (negative log-likelihood)
  How likely the true values are under the predicted Gaussian:
      NLL = 0.5 * (log(2 pi var) + (y - mean)^2 / var),
  added up over the 7 box values and then averaged over positive anchors
  (nats per box). Lower is better. It punishes both too small and too large
  variances.

Only running counts and sums are stored, so the millions of anchor
predictions never need to be kept in memory.

Usage (all inference scripts do this)
    acc = RegressionCalibrationAccumulator(n_reg_levels=10)
    for batch in test_loader:
        ...
        acc.update(reg_mean, reg_var, batch)       # [B, 7A, H, W]
    eval_utils.eval_final_results(result_stat, out_dir, acc.summary())
"""
import math

import numpy as np
import torch


def _normal_cdf(z):
    """Standard normal CDF Phi(z) for a torch tensor."""
    # Phi(z) = 0.5 * (1 + erf(z / sqrt(2))), so SciPy is not needed.
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def _get_reg_targets(label_dict):
    """Get the encoded box targets [B, H, W, 7A] from the label dict
    (OpenCOOD calls them "targets"; two other names are also accepted)."""
    for key in ("targets", "reg_targets", "regression_targets"):
        if key in label_dict:
            return label_dict[key]
    raise KeyError(
        "Could not find encoded regression targets in label_dict. "
        "Expected one of: targets, reg_targets, regression_targets."
    )


def _as_bhwa(x, anchors):
    """Bring an anchor label tensor to the shape [B, H, W, A]."""
    if x.ndim != 4:
        raise ValueError(f"Expected a 4-D label tensor, got {tuple(x.shape)}")
    # OpenCOOD labels are normally [B,H,W,A].
    if x.shape[-1] == anchors:
        return x
    # Also accept [B, A, H, W].
    if x.shape[1] == anchors:
        return x.permute(0, 2, 3, 1).contiguous()
    raise ValueError(
        f"Cannot align label shape {tuple(x.shape)} with {anchors} anchors."
    )


def _reg_to_bhwa7(x, anchors):
    """Bring [B, 7*A, H, W] or [B, H, W, 7*A] to [B, H, W, A, 7]."""
    if x.ndim == 5 and x.shape[-2:] == (anchors, 7):
        return x
    if x.ndim != 4:
        raise ValueError(f"Expected 4-D regression tensor, got {tuple(x.shape)}")
    if x.shape[1] == anchors * 7:
        x = x.permute(0, 2, 3, 1).contiguous()
    elif x.shape[-1] != anchors * 7:
        raise ValueError(
            f"Cannot align regression shape {tuple(x.shape)} with {anchors} anchors."
        )
    return x.reshape(x.shape[0], x.shape[1], x.shape[2], anchors, 7)


class RegressionCalibrationAccumulator:
    """
    Collects regression ECE and NLL frame by frame.

    Stored counts (over all frames so far)
    --------------------------------------
    reg_levels : [L]     the levels p_l = (l + 0.5) / L
    reg_below  : [7, L]  for each box value: how many PIT values are <= p_l
    reg_count  : [7]     for each box value: how many PIT values in total
    nll_sum, nll_count   sum and count of the per-anchor NLL
    """

    def __init__(self, n_reg_levels=10, eps=1e-8):
        """
        Parameters
        ----------
        n_reg_levels : int
            Number of levels L for the ECE (thesis: 10).
        eps : float
            Smallest allowed variance (avoids division by zero).
        """
        self.n_reg_levels = int(n_reg_levels)
        self.eps = float(eps)

        # Use the middle of each bin (0.05, 0.15, ...), never exactly 0 or 1.
        self.reg_levels = (
            np.arange(self.n_reg_levels, dtype=np.float64) + 0.5
        ) / self.n_reg_levels
        self.reg_below = np.zeros((7, self.n_reg_levels), dtype=np.int64)
        self.reg_count = np.zeros(7, dtype=np.int64)

        self.nll_sum = 0.0
        self.nll_count = 0

    @torch.no_grad()
    def update(self, reg_mean, reg_var, batch_data):
        """
        Add one test batch.

        Parameters
        ----------
        reg_mean : Tensor [B, 7*A, H, W]
            Mean of the encoded box values (same layout as the model's "rm").
        reg_var : Tensor [B, 7*A, H, W]
            Variance of the encoded box values (the total variance the method
            gives: model part + noise part).
        batch_data : dict
            The batch. batch_data["ego"]["label_dict"] gives pos_equal_one
            (which anchors match a ground-truth box) and the encoded targets.

        Only positive anchors are used. So all methods of the same detector are
        scored on exactly the same anchors, no matter what they detect.
        """
        label_dict = batch_data["ego"]["label_dict"]
        anchors = int(reg_mean.shape[1]) // 7
        pos = _as_bhwa(label_dict["pos_equal_one"], anchors).to(reg_mean.device)
        pos_mask = pos > 0
        if not pos_mask.any():
            return

        target = _get_reg_targets(label_dict).to(reg_mean.device)
        mu = _reg_to_bhwa7(reg_mean, anchors)[pos_mask]                # [Npos, 7]
        var = _reg_to_bhwa7(reg_var, anchors).clamp_min(self.eps)[pos_mask]
        target = _reg_to_bhwa7(target, anchors)[pos_mask]

        resid = target - mu
        # Yaw: training uses sin(pred - gt) (add_sin_difference), so the
        # predicted variance is the variance of sin(dyaw). Use the same error
        # here. A 180-degree flip then counts as zero error, as in training.
        resid[:, 6] = torch.sin(resid[:, 6])
        resid = resid.double()
        var = var.double()

        # Regression ECE: PIT values for each box value.
        pit = _normal_cdf(resid / torch.sqrt(var)).clamp(0.0, 1.0).cpu().numpy()
        for d in range(7):
            vals = pit[:, d]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            self.reg_count[d] += vals.size
            # Count how many PIT values are below each level.
            self.reg_below[d] += (vals[:, None] <= self.reg_levels[None, :]).sum(axis=0)

        # NLL: add up the 7 box values, one number per positive anchor.
        nll = 0.5 * (torch.log(2.0 * math.pi * var) + resid ** 2 / var)
        nll = nll.sum(dim=1)
        nll = nll[torch.isfinite(nll)]
        self.nll_sum += float(nll.sum())
        self.nll_count += int(nll.numel())

    def summary(self):
        """
        Final results over all batches given to update().

        Returns
        -------
        dict
            regression_ece : mean over the 7 box values of
                             mean over levels of |measured(p) - p|  (lower = better)
            nll            : mean NLL per positive anchor, added up over the
                             7 box values, in nats                  (lower = better)
        NaN if no positive anchor was seen.
        """
        dim_eces = []
        for d in range(7):
            n = int(self.reg_count[d])
            if n:
                empirical = self.reg_below[d] / n
                dim_eces.append(float(np.abs(empirical - self.reg_levels).mean()))
        reg_ece = float(np.mean(dim_eces)) if dim_eces else float("nan")
        nll = self.nll_sum / self.nll_count if self.nll_count else float("nan")
        return {"regression_ece": reg_ece, "nll": float(nll)}
