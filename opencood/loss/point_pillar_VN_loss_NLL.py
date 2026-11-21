"""
Loss for variance-network models, with a (beta-)Gaussian NLL.

Used by the "VN beta-NLL" models (point_pillar_*_VN.py, loss
core_method ``point_pillar_VN_loss_NLL``). The loss has three parts:

    total = cls_weight * focal loss            (class, same as baseline)
          + reg        * SmoothL1(rm, target)  (box mean, same as baseline)
          + unc_weight * beta-NLL(rm_logvar)   (box variance, new)

Important choice: the box MEAN is still trained only by the normal
SmoothL1 loss. The NLL gets a detached mean (``detach_mean: true``), so it
only trains the variance head. Learning the uncertainty therefore cannot
change the detections, and AP stays at the baseline level.

Settings (loss.args in the yaml)
--------------------------------
    cls_weight, reg      same as the baseline PointPillarLoss
    log_var_min/max      limits for the predicted log-variance (-7 / 7)
    beta_nll             beta of beta-NLL (0 = plain NLL; thesis: 0.5)
    unc_weight           weight of the NLL part (default 1.0)
    detach_mean          stop the NLL from changing the mean (default True)

All box values are encoded [x, y, z, h, w, l, yaw]. For yaw the sin trick
is used (add_sin_difference), so the variance of value 6 is the variance
of sin(dyaw).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class WeightedSmoothL1Loss(nn.Module):
    """
    Code-wise Weighted Smooth L1 Loss modified based on fvcore.nn.smooth_l1_loss
    https://github.com/facebookresearch/fvcore/blob/master/fvcore/nn/smooth_l1_loss.py
                  | 0.5 * x ** 2 / beta   if abs(x) < beta
    smoothl1(x) = |
                  | abs(x) - 0.5 * beta   otherwise,
    where x = input - target.
    """
    def __init__(self, beta: float = 1.0 / 9.0, code_weights: list = None):
        """
        Args:
            beta: Scalar float.
                L1 to L2 change point.
                For beta values < 1e-5, L1 loss is computed.
            code_weights: (#codes) float list if not None.
                Code-wise weights.
        """
        super(WeightedSmoothL1Loss, self).__init__()
        self.beta = beta
        if code_weights is not None:
            self.code_weights = np.array(code_weights, dtype=np.float32)
            self.code_weights = torch.from_numpy(self.code_weights).cuda()

    @staticmethod
    def smooth_l1_loss(diff, beta):
        """Smooth L1 of each element of diff (plain L1 if beta < 1e-5)."""
        if beta < 1e-5:
            loss = torch.abs(diff)
        else:
            n = torch.abs(diff)
            loss = torch.where(n < beta, 0.5 * n ** 2 / beta, n - 0.5 * beta)

        return loss

    def forward(self, input: torch.Tensor,
                target: torch.Tensor, weights: torch.Tensor = None):
        """
        Args:
            input: (B, #anchors, #codes) float tensor.
                Ecoded predicted locations of objects.
            target: (B, #anchors, #codes) float tensor.
                Regression targets.
            weights: (B, #anchors) float tensor if not None.

        Returns:
            loss: (B, #anchors) float tensor.
                Weighted smooth l1 loss without reduction.
        """
        target = torch.where(torch.isnan(target), input, target)  # ignore nan targets

        diff = input - target
        loss = self.smooth_l1_loss(diff, self.beta)

        # anchor-wise weighting
        if weights is not None:
            assert weights.shape[0] == loss.shape[0] and weights.shape[1] == loss.shape[1]
            loss = loss * weights.unsqueeze(-1)

        return loss


class GaussianNLLRegLoss(nn.Module):
    """
    Gaussian NLL with a variance per box value (the constant is left out).

        L = 0.5 * exp(-s) * diff^2 + 0.5 * s,   s = log(variance)

    L is smallest when exp(s) = diff^2, so the model learns a variance that
    matches its real squared error.

    beta > 0 gives beta-NLL (Seitzer et al., ICLR 2022): each element is
    multiplied by variance^beta (without gradient). Without this, anchors with
    a very small variance get huge gradients (from exp(-s)) and training
    becomes unstable. The best variance stays the same. beta = 0 is the plain
    NLL.
    """

    def __init__(self,
                 logvar_min=-7.0,
                 logvar_max=7.0,
                 beta=0.0):
        """
        Parameters
        ----------
        logvar_min, logvar_max : float
            The log-variance is limited to this range (for stability; the same
            limits are used at test time).
        beta : float
            beta of beta-NLL; 0 = plain NLL.
        """
        super().__init__()

        self.logvar_min = logvar_min
        self.logvar_max = logvar_max
        self.beta = beta

    def forward(self,
                input,
                target,
                logvar,
                weights=None):
        """
        Parameters
        ----------
        input   : (B, #anchors, 7) predicted box mean (encoded)
        target  : (B, #anchors, 7) encoded box target
        logvar  : (B, #anchors, 7) predicted log-variance
        weights : (B, #anchors) anchor weights (1 / number of positives on
                  positive anchors, 0 elsewhere), or None

        Returns
        -------
        (B, #anchors, 7) loss per element (not summed).
        """

        target = torch.where(torch.isnan(target), input, target) #To avoid nan errors

        diff = input - target

        # limit the log-variance
        logvar = torch.clamp(
            logvar,
            self.logvar_min,
            self.logvar_max
        )


        precision = torch.exp(-logvar)

        loss = 0.5 * precision * diff ** 2 + 0.5 * logvar

        if self.beta > 0:
            loss = loss * torch.exp(self.beta * logvar).detach()

        if weights is not None:
            loss *= weights.unsqueeze(-1)

        return loss


class PointPillarVNLossNLL(nn.Module):
    """
    beta-NLL loss: the normal PointPillar loss (focal loss for the
    class + SmoothL1 for the boxes) plus a beta-NLL term that trains the
    variance head. See the top of this file. Needs "psm", "rm" and "rm_logvar"
    in output_dict.
    """

    def __init__(self, args):
        """args = the loss.args part of the yaml config."""
        super(PointPillarVNLossNLL, self).__init__()
        self.reg_loss_func = WeightedSmoothL1Loss()
        logvar_min = args.get('log_var_min', -7.0)
        logvar_max = args.get('log_var_max', 7.0)
        self.nll_reg_loss_func = GaussianNLLRegLoss(
            logvar_min=logvar_min,
            logvar_max=logvar_max,
            beta=args.get('beta_nll', 0.0))
        # SmoothL1 trains the box mean exactly like the baseline. The
        # uncertainty term only trains the variance (it gets a detached mean),
        # so learning the uncertainty cannot make the detections (AP) worse.
        self.unc_weight = args.get('unc_weight', 1.0)
        self.detach_mean = args.get('detach_mean', True)
        self.alpha = 0.25
        self.gamma = 2.0

        self.cls_weight = args['cls_weight']
        self.reg_coe = args['reg']
        self.loss_dict = {}

    def forward(self, output_dict, target_dict):
        """
        Compute the total loss of one batch.

        output_dict: psm [B, A, H, W], rm [B, 7A, H, W], rm_logvar [B, 7A, H, W].
        target_dict: pos_equal_one and neg_equal_one ([B, H, W, A]) and
        targets ([B, H, W, 7A]).

        Returns the total loss (one number). The parts are saved in
        self.loss_dict for logging.
        """
        rm = output_dict['rm']
        psm = output_dict['psm']
        rm_logvar = output_dict['rm_logvar']
        targets = target_dict['targets']

        cls_preds = psm.permute(0, 2, 3, 1).contiguous()

        box_cls_labels = target_dict['pos_equal_one']
        box_cls_labels = box_cls_labels.view(psm.shape[0], -1).contiguous()
        box_cls_labels_neg = target_dict['neg_equal_one']
        box_cls_labels_neg = \
            box_cls_labels_neg.view(psm.shape[0], -1).contiguous()

        # Anchor weights, same as the baseline: positive and negative anchors
        # count for the class loss, only positive anchors for the box loss.
        # Both are divided by the number of positive anchors.
        positives = box_cls_labels > 0
        negatives = box_cls_labels_neg > 0

        negative_cls_weights = negatives * 1.0
        cls_weights = (negative_cls_weights + 1.0 * positives).float()
        reg_weights = positives.float()

        pos_normalizer = positives.sum(1, keepdim=True).float()
        reg_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_targets = box_cls_labels
        cls_targets = cls_targets.unsqueeze(dim=-1)

        cls_targets = cls_targets.squeeze(dim=-1)
        one_hot_targets = torch.zeros(
            *list(cls_targets.shape), 2,
            dtype=cls_preds.dtype, device=cls_targets.device
        )
        one_hot_targets.scatter_(-1, cls_targets.unsqueeze(dim=-1).long(), 1.0)
        cls_preds = cls_preds.view(psm.shape[0], -1, 1)
        one_hot_targets = one_hot_targets[..., 1:]

        cls_loss_src = self.cls_loss_func(cls_preds,
                                          one_hot_targets,
                                          weights=cls_weights)  # [N, M]
        cls_loss = cls_loss_src.sum() / psm.shape[0]
        conf_loss = cls_loss * self.cls_weight

        # Box values: [B, 7A, H, W] -> [B, H*W*A, 7] (one row per anchor)
        rm = rm.permute(0, 2, 3, 1).contiguous()
        rm = rm.view(rm.size(0), -1, 7)
        rm_logvar = rm_logvar.permute(0, 2, 3, 1).contiguous()
        rm_logvar = rm_logvar.view(rm_logvar.size(0), -1, 7)
        targets = targets.view(targets.size(0), -1, 7)

        box_preds_sin, reg_targets_sin = self.add_sin_difference(rm,
                                                                 targets)

        # Box mean: same SmoothL1 loss as the baseline
        loc_loss_src = self.reg_loss_func(box_preds_sin,
                                          reg_targets_sin,
                                          weights=reg_weights)
        reg_loss = loc_loss_src.sum() / rm.shape[0]
        reg_loss *= self.reg_coe

        # Variance: beta-NLL around the predicted mean, which is
        # detached. The sin-encoded yaw target also depends on the predicted
        # angle, so the target is detached too; then this loss cannot change
        # the mean.
        if self.detach_mean:
            mean_for_unc = box_preds_sin.detach()
            target_for_unc = reg_targets_sin.detach()
        else:
            mean_for_unc, target_for_unc = box_preds_sin, reg_targets_sin
        unc_loss_src = self.nll_reg_loss_func(
            mean_for_unc,
            target_for_unc,
            rm_logvar,
            weights=reg_weights
        )
        unc_loss = unc_loss_src.sum() / rm.shape[0]
        unc_loss *= self.unc_weight

        total_loss = reg_loss + unc_loss + conf_loss

        self.loss_dict.update({
            'total_loss': total_loss,
            'reg_loss': reg_loss,
            'unc_loss': unc_loss,
            'conf_loss': conf_loss,
            'avg_rm_logvar': rm_logvar.mean().item(),
            'mean_variance': torch.exp(rm_logvar).mean().item(),
            'mean_std': torch.exp(0.5 * rm_logvar).mean().item()
        })

        return total_loss

    def cls_loss_func(self, input: torch.Tensor,
                      target: torch.Tensor,
                      weights: torch.Tensor):
        """
        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets
            weights: (B, #anchors) float tensor.
                Anchor-wise weights.

        Returns:
            weighted_loss: (B, #anchors, #classes) float tensor after weighting.
        """
        pred_sigmoid = torch.sigmoid(input)
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)
        pt = target * (1.0 - pred_sigmoid) + (1.0 - target) * pred_sigmoid
        focal_weight = alpha_weight * torch.pow(pt, self.gamma)

        bce_loss = self.sigmoid_cross_entropy_with_logits(input, target)

        loss = focal_weight * bce_loss

        if weights.shape.__len__() == 2 or \
                (weights.shape.__len__() == 1 and target.shape.__len__() == 2):
            weights = weights.unsqueeze(-1)

        assert weights.shape.__len__() == loss.shape.__len__()

        return loss * weights

    @staticmethod
    def sigmoid_cross_entropy_with_logits(input: torch.Tensor, target: torch.Tensor):
        """ PyTorch Implementation for tf.nn.sigmoid_cross_entropy_with_logits:
            max(x, 0) - x * z + log(1 + exp(-abs(x))) in
            https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid_cross_entropy_with_logits

        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets

        Returns:
            loss: (B, #anchors, #classes) float tensor.
                Sigmoid cross entropy loss without reduction
        """
        loss = torch.clamp(input, min=0) - input * target + \
               torch.log1p(torch.exp(-torch.abs(input)))
        return loss

    @staticmethod
    def add_sin_difference(boxes1, boxes2, dim=6):
        """
        Yaw trick from SECOND: the predicted yaw becomes sin(yaw_pred) cos(yaw_gt)
        and the true yaw becomes cos(yaw_pred) sin(yaw_gt). Their difference is
        sin(yaw_pred - yaw_gt). This is smooth, and a 180-degree flip counts as no
        error.
        """
        assert dim != -1
        rad_pred_encoding = torch.sin(boxes1[..., dim:dim + 1]) * \
                            torch.cos(boxes2[..., dim:dim + 1])
        rad_tg_encoding = torch.cos(boxes1[..., dim:dim + 1]) * \
                          torch.sin(boxes2[..., dim:dim + 1])

        boxes1 = torch.cat([boxes1[..., :dim], rad_pred_encoding,
                            boxes1[..., dim + 1:]], dim=-1)
        boxes2 = torch.cat([boxes2[..., :dim], rad_tg_encoding,
                            boxes2[..., dim + 1:]], dim=-1)
        return boxes1, boxes2


    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        """
        Print out  the loss function for current iteration.

        Parameters
        ----------
        epoch : int
            Current epoch for training.
        batch_id : int
            The current batch.
        batch_len : int
            Total batch length in one iteration of training,
        writer : SummaryWriter
            Used to visualize on tensorboard
        """
        total_loss = self.loss_dict['total_loss']
        reg_loss = self.loss_dict['reg_loss']
        conf_loss = self.loss_dict['conf_loss']
        avg_rm_logvar = self.loss_dict.get('avg_rm_logvar', None)
        if pbar is None:
            print("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
                " || Loc Loss: %.4f" % (
                    epoch, batch_id + 1, batch_len,
                    total_loss.item(), conf_loss.item(), reg_loss.item()))
        else:
            pbar.set_description("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
                  " || Loc Loss: %.4f" % (
                      epoch, batch_id + 1, batch_len,
                      total_loss.item(), conf_loss.item(), reg_loss.item()))


        writer.add_scalar('Regression_loss', reg_loss.item(),
                          epoch*batch_len + batch_id)
        writer.add_scalar('Confidence_loss', conf_loss.item(),
                          epoch*batch_len + batch_id)
        if avg_rm_logvar is not None:
            writer.add_scalar('Avg_reg_logvar', avg_rm_logvar,
                              epoch*batch_len + batch_id)
        if 'unc_loss' in self.loss_dict:
            writer.add_scalar('Uncertainty_loss',
                              self.loss_dict['unc_loss'].item(),
                              epoch*batch_len + batch_id)

    def logging_da(self, epoch, batch_id, batch_len, writer, da_loss, pbar=None):
        """
        Print out  the domain adaption loss function for current iteration.
        This is only used on domain adaption track

        Parameters
        ----------
        epoch : int
            Current epoch for training.
        batch_id : int
            The current batch.
        batch_len : int
            Total batch length in one iteration of training,
        writer : SummaryWriter
            Used to visualize on tensorboard
        """
        total_loss = self.loss_dict['total_loss']
        reg_loss = self.loss_dict['reg_loss']
        conf_loss = self.loss_dict['conf_loss']
        if pbar is None:
            print("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
                " || Loc Loss: %.4f" % (
                    epoch, batch_id + 1, batch_len,
                    total_loss.item(), conf_loss.item(), reg_loss.item()))
        else:
            pbar.set_description("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
                  " || Loc Loss: %.4f || da_fea_loss: %.4f || da_ins_loss: %.4f" % (
                      epoch, batch_id + 1, batch_len,
                      total_loss.item(), conf_loss.item(), reg_loss.item(),
                      da_loss['fea_loss'].item(), da_loss['ins_loss'].item()))
        writer.add_scalar('Regression_loss', reg_loss.item(),
                          epoch*batch_len + batch_id)
        writer.add_scalar('Confidence_loss', conf_loss.item(),
                          epoch*batch_len + batch_id)

        writer.add_scalar('da_fea_loss', da_loss['fea_loss'].item(),
                        epoch*batch_len + batch_id)
        writer.add_scalar('da_ins_loss', da_loss['ins_loss'].item(),
                        epoch*batch_len + batch_id)

        writer.add_scalar(
            "MeanVariance",
            self.loss_dict["mean_variance"],
            epoch * batch_len + batch_id
        )

        writer.add_scalar(
            "MeanStd",
            self.loss_dict["mean_std"],
            epoch * batch_len + batch_id
        )