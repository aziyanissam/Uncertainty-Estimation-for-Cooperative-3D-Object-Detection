"""
Shared part of the two variance-network (VN) losses.

The VN models predict a log-variance ``rm_logvar`` for every box value next
to the usual ``psm`` (class) and ``rm`` (box). Their loss is the normal
PointPillar loss plus one extra term for the variance:

    total = cls_weight * focal loss            (class, same as baseline)
          + reg        * SmoothL1(rm, target)  (box mean, same as baseline)
          + unc_weight * uncertainty loss      (box variance, new)

The uncertainty loss is beta-NLL in point_pillar_VN_loss_NLL.py and the
Energy Score in point_pillar_VN_loss_ES.py. Only that term differs, so the
rest lives here.

With ``detach_mean: true`` (default) the uncertainty loss sees a detached
mean and target, so it cannot move the box mean directly. The variance head
still shares the backbone with the other heads, so AP can shift a little
compared with the baseline.

Extra settings (loss.args in the yaml), on top of the baseline ones:
    unc_weight     weight of the uncertainty term (default 1.0)
    detach_mean    stop the uncertainty term from moving the mean (default True)
    log_var_min    lower limit of the log-variance (default -7)
    log_var_max    upper limit of the log-variance (default 7)

All box values are encoded [x, y, z, h, w, l, yaw]. For yaw the sin trick is
used (add_sin_difference), so the variance of value 6 is the variance of
sin(dyaw).
"""
import torch

from opencood.loss.point_pillar_loss import PointPillarLoss


class PointPillarVNLossBase(PointPillarLoss):
    """
    Baseline PointPillar loss + an uncertainty term on ``rm_logvar``.

    Subclasses pass the uncertainty loss as ``unc_loss_func``. It is called as
    ``unc_loss_func(mean, target, logvar, weights=reg_weights)`` and must
    return a per-anchor (or per-value) loss that is summed here.
    """

    def __init__(self, args, unc_loss_func):
        super().__init__(args)
        self.unc_loss_func = unc_loss_func
        self.unc_weight = args.get('unc_weight', 1.0)
        self.detach_mean = args.get('detach_mean', True)

    def forward(self, output_dict, target_dict):
        """
        output_dict: psm [B, A, H, W], rm [B, 7A, H, W], rm_logvar [B, 7A, H, W].
        target_dict: pos_equal_one, neg_equal_one ([B, H, W, A]) and
        targets ([B, H, W, 7A]).

        Returns the total loss. The parts are saved in self.loss_dict.
        """
        # Focal loss + SmoothL1, exactly as in the baseline.
        super().forward(output_dict, target_dict)
        reg_loss = self.loss_dict['reg_loss']
        conf_loss = self.loss_dict['conf_loss']

        # [B, 7A, H, W] -> [B, H*W*A, 7], one row per anchor
        batch_size = output_dict['rm'].shape[0]
        rm = output_dict['rm'].permute(0, 2, 3, 1).contiguous()
        rm = rm.view(batch_size, -1, 7)
        rm_logvar = output_dict['rm_logvar'].permute(0, 2, 3, 1).contiguous()
        rm_logvar = rm_logvar.view(batch_size, -1, 7)
        targets = target_dict['targets'].view(batch_size, -1, 7)
        box_preds_sin, reg_targets_sin = self.add_sin_difference(rm, targets)

        # Same anchor weights as the box loss of the baseline:
        # 1 / (number of positives) on positive anchors, 0 elsewhere.
        positives = target_dict['pos_equal_one'].view(batch_size, -1) > 0
        reg_weights = positives.float()
        reg_weights /= torch.clamp(positives.sum(1, keepdim=True).float(),
                                   min=1.0)

        # The sin-encoded yaw target also depends on the predicted angle, so
        # the target is detached together with the mean.
        if self.detach_mean:
            box_preds_sin = box_preds_sin.detach()
            reg_targets_sin = reg_targets_sin.detach()
        unc_loss = self.unc_loss_func(box_preds_sin, reg_targets_sin,
                                      rm_logvar, weights=reg_weights)
        unc_loss = unc_loss.sum() / batch_size * self.unc_weight

        total_loss = reg_loss + unc_loss + conf_loss

        # Raw (not clamped) values over all anchors, only for monitoring.
        self.loss_dict.update({
            'total_loss': total_loss,
            'unc_loss': unc_loss,
            'avg_rm_logvar': rm_logvar.mean().item(),
            'mean_variance': torch.exp(rm_logvar).mean().item(),
            'mean_std': torch.exp(0.5 * rm_logvar).mean().item(),
        })
        return total_loss

    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        """Baseline logging + mean log-variance and uncertainty loss."""
        super().logging(epoch, batch_id, batch_len, writer, pbar)
        step = epoch * batch_len + batch_id
        writer.add_scalar('Avg_reg_logvar', self.loss_dict['avg_rm_logvar'], step)
        writer.add_scalar('Uncertainty_loss', self.loss_dict['unc_loss'].item(), step)

    def logging_da(self, epoch, batch_id, batch_len, writer, da_loss, pbar=None):
        """Baseline domain-adaptation logging + mean variance and std."""
        super().logging_da(epoch, batch_id, batch_len, writer, da_loss, pbar)
        step = epoch * batch_len + batch_id
        writer.add_scalar('MeanVariance', self.loss_dict['mean_variance'], step)
        writer.add_scalar('MeanStd', self.loss_dict['mean_std'], step)
