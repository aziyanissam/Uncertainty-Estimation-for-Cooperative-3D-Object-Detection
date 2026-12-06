"""
Test a detector with Laplace uncertainty (step 2 of 2).

Step 1 is compute_laplace.py: it saves the curvature F from the training
data. This script uses that file. For every test frame it:

1. Builds the posterior (a std for every selected weight) from F.
   The prior precision P0 is chosen automatically ("--prior_precision auto").
2. Computes, for every anchor, the mean and variance of the output.
   There are three ways ("--predictive"):

     glm         Exact formula for the two last layers (default for
                 --param_scope heads). A head output is
                 y = W * f + b, so Var[y] = sum(f^2 * std_W^2) + std_b^2.
     linearized  For the whole network (default for --param_scope full).
                 The network is approximated by a straight line around the
                 trained weights. Mean = normal output of the trained model.
                 Variance is estimated with --num_samples random directions
                 (Jacobian-vector products, "JVP").
     sample      Plain Monte Carlo: put random weights in the network, run it
                 --num_samples times, take mean and variance.

3. Adds the noise (aleatoric) variance if --regression_variance total:
   noise_var from training for normal models, exp(rm_logvar) for
   variance-network models.
4. Runs the normal OpenCOOD post-processing (score threshold, NMS) on the
   mean output. Each final box keeps the variance of its anchor.
5. Computes AP / TP / FP (IoU 0.3, 0.5, 0.7), regression ECE and NLL and
   writes them to <laplace_dir>/eval.yaml. One .npz file per frame is saved
   for metrics/plot_heatmap.py.

Usage
-----
    python opencood/uncertainty_laplace/inference_laplace.py \
        --model_dir opencood/logs/<run> --param_scope heads
    python opencood/uncertainty_laplace/inference_laplace.py \
        --model_dir opencood/logs/<run> --param_scope full --num_samples 200
"""

import argparse
import contextlib
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils, extra_gt
from opencood.utils import eval_utils
from opencood.uncertainty_laplace.diagonal_laplace import DiagonalLaplace
from opencood.models.sub_modules import fuse_utils
from opencood.models.sub_modules import torch_transformation_utils
from einops import rearrange
from metrics.calibration_utils import RegressionCalibrationAccumulator



def parse_args():
    """Read the command-line options (see the help text of each one)."""

    parser = argparse.ArgumentParser(
        description="OpenCOOD inference with diagonal Laplace uncertainty."
    )

    parser.add_argument(
        "--model_dir",
        required=True,
        type=str,
        help="Directory containing the trained OpenCOOD checkpoint.",
    )

    parser.add_argument(
        "--laplace_dir",
        default=None,
        type=str,
        help=(
            "Directory containing Laplace artifacts and receiving Laplace "
            "inference outputs. Default: <model_dir>_laplace"
        ),
    )

    parser.add_argument(
        "--laplace_path",
        default=None,
        type=str,
        help=(
            "Saved curvature file. "
            "Default: <laplace_dir>/laplace_diag.pt"
        ),
    )

    parser.add_argument(
        "--param_scope",
        default="heads",
        choices=["heads", "full"],
        help=(
            "'heads': cls_head/reg_head (last layer). 'full': the complete "
            "detector. BatchNorm is never included. Must match compute_laplace.py."
        ),
    )
    parser.add_argument(
        "--scope_modules",
        default=None,
        type=str,
        help=(
            "Comma-separated module prefixes that override --param_scope. "
            "Must match compute_laplace.py."
        ),
    )

    parser.add_argument(
        "--alpha",
        default=1.0,
        type=float,
        help=(
            "Laplace posterior covariance scaling (temperature). "
            "1.0 = standard Laplace posterior."
        ),
    )

    parser.add_argument(
        "--prior_precision",
        default="auto",
        type=str,
        help=(
            "Gaussian prior precision, or 'auto' to choose it by maximising "
            "the Laplace marginal likelihood on the training curvature."
        ),
    )

    parser.add_argument(
        "--prior_per_module",
        default=1,
        type=int,
        choices=[0, 1],
        help=(
            "With --prior_precision auto: 1 (default) = one prior precision "
            "per module (layer-wise), 0 = one scalar for all parameters."
        ),
    )

    parser.add_argument(
        "--regression_variance",
        default="total",
        choices=["total", "epistemic"],
        help=(
            "'total': epistemic (Laplace) + aleatoric variance. Aleatoric is "
            "exp(rm_logvar) for variance-network models, otherwise the "
            "training-set observation noise. 'epistemic': Laplace only."
        ),
    )

    parser.add_argument(
        "--predictive",
        default=None,
        choices=["glm", "linearized", "sample"],
        help=(
            "'glm': exact closed-form linearised predictive, only for "
            "--param_scope heads (outputs are linear in the head weights); "
            "default for heads. 'linearized': linearised (GLM) predictive "
            "for deeper scopes: mean = MAP output, variance from J*dtheta "
            "(forward-mode JVP) over --num_samples posterior weight samples; "
            "default for full (each JVP runs through the whole detector). 'sample': plain Monte Carlo through the "
            "nonlinear network (weights perturbed in the forward pass)."
        ),
    )

    parser.add_argument(
        "--num_samples",
        default=20,
        type=int,
        help=(
            "Number of samples. 'linearized': JVP samples for the variance; "
            "'sample': weight samples. Not used by 'glm'."
        ),
    )

    parser.add_argument(
        "--seed",
        default=0,
        type=int,
        help="Seed for the posterior weight samples ('sample' mode).",
    )


    parser.add_argument(
        "--device",
        default=None,
        type=str,
        help="cuda, cuda:0, cpu, etc.",
    )

    parser.add_argument(
        "--num_workers",
        default=4,
        type=int,
    )

    extra_gt.add_argument(parser)

    return parser.parse_args()


def resolve_device(device_argument):
    """Use the given device; else CUDA if there is a GPU; else CPU."""

    if device_argument is not None:
        return torch.device(device_argument)

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def move_to_device(data, device):
    """Move every tensor inside a (nested) OpenCOOD batch to the device."""

    if torch.is_tensor(data):
        return data.to(
            device,
            non_blocking=True,
        )

    if isinstance(data, dict):
        return {
            key: move_to_device(value, device)
            for key, value in data.items()
        }

    if isinstance(data, list):
        return [
            move_to_device(value, device)
            for value in data
        ]

    if isinstance(data, tuple):
        return tuple(
            move_to_device(value, device)
            for value in data
        )

    return data


# ==============================================================
# Classification uncertainty helpers
# ==============================================================

def binary_entropy(probability, eps=1e-8):
    """Entropy of a yes / no probability, -p log p - (1-p) log(1-p), in nats."""

    p = probability.clamp(
        min=eps,
        max=1.0 - eps,
    )

    return -(
        p * torch.log(p)
        +
        (1.0 - p)
        * torch.log(1.0 - p)
    )


def compute_classification_uncertainty(
    probability_samples,
):
    """
    Summarise T random class probabilities per anchor (for --predictive sample).

    Returns the mean probability, its variance, the entropy of the mean
    ("predictive entropy"), the mean entropy of each run ("expected entropy")
    and their difference, the mutual information. The mutual information is
    the model (epistemic) part of the class uncertainty.
    """
    # probability_samples has shape [T, B, anchors, H, W], T = number of runs.

    mean_probability = probability_samples.mean(
        dim=0
    )

    probability_variance = probability_samples.var(
        dim=0,
        unbiased=False,
    )

    predictive_entropy = binary_entropy(
        mean_probability
    )

    expected_entropy = binary_entropy(
        probability_samples
    ).mean(
        dim=0
    )

    # Model (epistemic) part of the class uncertainty.
    mutual_information = (
        predictive_entropy
        - expected_entropy
    ).clamp_min(
        0.0
    )

    return {
        "mean_probability":
            mean_probability,

        "variance":
            probability_variance,

        "predictive_entropy":
            predictive_entropy,

        "expected_entropy":
            expected_entropy,

        "mutual_information":
            mutual_information,
    }


# ==============================================================
# Regression uncertainty
# ==============================================================

def compute_regression_uncertainty(
    regression_samples,
):
    """Mean, variance and std over the T runs (dim 0) of the box values
    [T, B, 7A, H, W] (for --predictive sample)."""

    mean_regression = regression_samples.mean(
        dim=0
    )

    regression_variance = regression_samples.var(
        dim=0,
        unbiased=False,
    )

    regression_std = torch.sqrt(
        regression_variance.clamp_min(0.0)
    )

    return {
        "mean":
            mean_regression,

        "variance":
            regression_variance,

        "std":
            regression_std,
    }


# ==============================================================
# Probability -> logit
# ==============================================================

def probability_to_logit(
    probability,
    eps=1e-6,
):
    """Inverse of sigmoid, sigmoid(logit(p)) == p. OpenCOOD post-processing
    expects logits, so we turn the mean probability back into a logit."""

    p = probability.clamp(
        min=eps,
        max=1.0 - eps,
    )

    return torch.log(
        p / (1.0 - p)
    )


# ==============================================================
# Laplace posterior inference
# ==============================================================

@torch.no_grad()
def laplace_forward(
    laplace_model,
    ego_data,
    num_samples,
):
    """
    Plain Monte Carlo (--predictive sample).

    num_samples times: draw random weights, put them in the detector, run it,
    and keep sigmoid(psm), rm and (variance-network models) rm_logvar.
    The trained weights are put back at the end, even after an error.

    Returns a dict with "classification" (see
    compute_classification_uncertainty), "regression" (mean / variance / std),
    "logvar_samples" ([T, ...] or None) and the raw samples.
    """

    if num_samples < 1:
        raise ValueError(
            "num_samples must be >= 1."
        )

    classification_samples = []
    regression_samples = []
    logvar_samples = []

    try:

        for sample_idx in range(
            num_samples
        ):

            # --------------------------------------------------
            # Draw random weights from the posterior
            # --------------------------------------------------

            laplace_model.sample_weights()

            # --------------------------------------------------
            # Detector forward pass
            # --------------------------------------------------

            output_dict = laplace_model.model(
                ego_data
            )

            classification_logits = (
                output_dict["psm"]
            )

            regression_output = (
                output_dict["rm"]
            )

            # --------------------------------------------------
            # Turn logits into probabilities BEFORE taking the mean.
            # The mean of sigmoid(z) is not the same as sigmoid of the mean of z,
            # and the correct Bayesian answer is the mean probability.
            # --------------------------------------------------

            classification_probability = (
                torch.sigmoid(
                    classification_logits
                )
            )

            classification_samples.append(
                classification_probability.detach()
            )

            regression_samples.append(
                regression_output.detach()
            )

            # Variance-network models also predict a noise (aleatoric) variance.
            if "rm_logvar" in output_dict:
                logvar_samples.append(
                    output_dict["rm_logvar"].detach()
                )

    finally:

        # Important: never leave random weights in the detector.
        laplace_model.restore_map_weights()

    classification_samples = torch.stack(
        classification_samples,
        dim=0,
    )

    regression_samples = torch.stack(
        regression_samples,
        dim=0,
    )

    classification = (
        compute_classification_uncertainty(
            classification_samples
        )
    )

    regression = (
        compute_regression_uncertainty(
            regression_samples
        )
    )

    return {
        "classification":
            classification,

        "regression":
            regression,

        "logvar_samples":
            torch.stack(logvar_samples, dim=0) if logvar_samples else None,

        "classification_samples":
            classification_samples,

        "regression_samples":
            regression_samples,
    }


def laplace_forward_glm(
    laplace_model,
    ego_data,
):
    """
    Exact mean and variance for a posterior on the two last layers (heads).

    A head output at one BEV cell is  y = W * f + b  (f = input feature).
    With weight std s_W and bias std s_b, y is Gaussian with
        mean     = W * f + b                 (the normal output)
        variance = sum_k f_k^2 * s_Wk^2 + s_b^2
    This is a 1x1 convolution of f^2 with s_W^2. Because y is linear in the
    weights, the formula is exact: no random sampling is needed
    (the "GLM predictive", Laplace Redux 2021).

    For the class score we turn the logit mean mu and variance v into:
    - mean probability: sigmoid(mu / sqrt(1 + pi/8 * v))  (MacKay 1992),
    - probability variance: (p (1 - p))^2 * v,  p = sigmoid(mu),
    - mutual information (model part): about 0.5 * p (1 - p) * v  (nats).
      We checked this against a Monte Carlo run with 4 million samples: the
      error is below 0.5% for v <= 0.01 and about 5% at v = 0.1.
    """
    model = laplace_model.model
    sigma = laplace_model.sigma
    for name in ("cls_head.weight", "cls_head.bias",
                 "reg_head.weight", "reg_head.bias"):
        if name not in sigma:
            raise ValueError(
                f"GLM predictive needs a posterior on {name} "
                "(use --param_scope heads)."
            )

    # One normal forward pass. The hook saves the feature map f that goes
    # into the heads (cls_head and reg_head get the same input).
    laplace_model.restore_map_weights()

    captured = {}

    def hook(_module, inputs, _output):
        captured["feature"] = inputs[0].detach()

    handle = model.cls_head.register_forward_hook(hook)
    try:
        output_dict = model(ego_data)
    finally:
        handle.remove()

    feature_sq = captured["feature"] ** 2

    def head_variance(prefix):
        # Var[y_o] = sum over c of f_c^2 * std_W[o,c]^2 + std_b[o]^2,
        # computed as a 1x1 convolution of f^2 with the weight variances.
        var_w = sigma[prefix + ".weight"] ** 2
        var_b = sigma[prefix + ".bias"] ** 2
        return F.conv2d(feature_sq, var_w) + var_b.view(1, -1, 1, 1)

    logit_mean = output_dict["psm"].detach()
    logit_var = head_variance("cls_head")
    reg_mean = output_dict["rm"].detach()
    reg_var = head_variance("reg_head")

    classification = _classification_from_logit_moments(logit_mean, logit_var)

    logvar = output_dict.get("rm_logvar")

    return {
        "classification": classification,
        "regression": {
            "mean": reg_mean,
            "variance": reg_var,
            "std": reg_var.clamp_min(0.0).sqrt(),
        },
        "logvar_samples":
            logvar.detach().unsqueeze(0) if logvar is not None else None,
        "classification_samples": None,
        "regression_samples": None,
    }


def _classification_from_logit_moments(logit_mean, logit_var):
    """
    Class uncertainty from a Gaussian logit (same formulas as in
    laplace_forward_glm), without random sampling.

    Parameters
    ----------
    logit_mean : Tensor [B, A, H, W]   logit mean mu (normal model output).
    logit_var  : Tensor [B, A, H, W]   logit variance v.

    Returns
    -------
    dict with mean_probability, variance, logit_variance, predictive_entropy,
    expected_entropy and mutual_information (about 0.5 * p (1-p) * v).
    """
    mean_probability = torch.sigmoid(
        logit_mean / torch.sqrt(1.0 + (np.pi / 8.0) * logit_var)
    )
    p_map = torch.sigmoid(logit_mean)
    bernoulli_var = p_map * (1.0 - p_map)
    predictive_entropy = binary_entropy(mean_probability)
    mutual_information = 0.5 * bernoulli_var * logit_var
    return {
        "mean_probability": mean_probability,
        "variance": bernoulli_var ** 2 * logit_var,
        "logit_variance": logit_var,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": predictive_entropy - mutual_information,
        "mutual_information": mutual_information,
    }


# Becomes True when the model uses an operation that the fast JVP
# (torch.func.jvp) does not support. Then the slower double-backward JVP
# is used for all later frames.
_FORWARD_AD_UNSUPPORTED = False

_FORWARD_AD_ERROR_HINTS = ("forward ad", "forward-mode", "forward mode", "jvp",
                           "dual", "tangent", "functorch", "data-dependent")


def _is_forward_ad_error(err):
    """True if the error means "this operation has no forward-mode support".
    Any other error is a real bug and is raised again."""
    if isinstance(err, NotImplementedError):
        return True
    message = str(err).lower()
    return any(hint in message for hint in _FORWARD_AD_ERROR_HINTS)


def _jvp_double_backward(fn, primals, tangents):
    """
    Compute J * tangent using only normal backward passes
    ("double-backward trick").

    g(u) = J^T u is linear in u, so the gradient of <g(u), v> with respect to
    u is J v. This works for every operation that has a backward, and gives the
    same numbers as torch.func.jvp, but needs one forward and two backward
    passes, so it is slower.
    """
    names = list(primals)
    with torch.enable_grad():
        inputs = [primals[n].detach().requires_grad_(True) for n in names]
        outputs = fn(dict(zip(names, inputs)))
        dummies = [torch.zeros_like(o, requires_grad=True) for o in outputs]
        grads = torch.autograd.grad(outputs, inputs, grad_outputs=dummies,
                                    create_graph=True, allow_unused=True)
        used = [(g, tangents[n]) for g, n in zip(grads, names) if g is not None]
        jv = torch.autograd.grad([g for g, _ in used], dummies,
                                 grad_outputs=[t for _, t in used],
                                 allow_unused=True)
    return tuple(torch.zeros_like(o).detach() if j is None else j.detach()
                 for o, j in zip(outputs, jv))


def _linearized_result(fn, primals, laplace_model, output_dict, num_samples,
                       generator):
    """
    Variance of the linearised network: diag(J Sigma J^T).

    J is the Jacobian of the outputs with respect to the selected weights and
    Sigma is the posterior covariance. If dtheta ~ N(0, Sigma), then
    J * dtheta ~ N(0, J Sigma J^T). So the mean of (J * dtheta)^2 over many
    random dtheta is an unbiased estimate of the variance we want.
    Each dtheta is sigma * N(0, 1), and each J * dtheta is one JVP.
    The mean output is the normal output of the trained model.

    Parameters
    ----------
    fn : callable
        weights dict -> (psm, rm): the detector as a function of the selected
        weights.
    primals : dict
        Trained values of the selected weights.
    laplace_model : DiagonalLaplace
        Gives param_names and the posterior std sigma.
    output_dict : dict
        Normal model output (gives the mean and rm_logvar).
    num_samples : int
        Number of random directions (JVPs).
    generator : torch.Generator
        Random generator with a fixed seed, so results can be repeated.

    Returns
    -------
    Same dict as laplace_forward_glm.
    """
    global _FORWARD_AD_UNSUPPORTED
    names = laplace_model.param_names
    sigma = laplace_model.sigma
    logit_var = torch.zeros_like(output_dict["psm"])
    reg_var = torch.zeros_like(output_dict["rm"])
    with torch.no_grad():
        for _ in range(num_samples):
            tangents = {
                n: sigma[n] * torch.randn(
                    primals[n].shape, device=primals[n].device,
                    generator=generator)
                for n in names
            }
            # Fast way first: torch.func.jvp. If the model has an operation it does
            # not support, switch (for good) to the slower double-backward JVP,
            # which gives the same numbers.
            if not _FORWARD_AD_UNSUPPORTED:
                try:
                    _, (t_psm, t_rm) = torch.func.jvp(fn, (primals,), (tangents,))
                except (NotImplementedError, RuntimeError) as err:
                    if not _is_forward_ad_error(err):
                        raise
                    _FORWARD_AD_UNSUPPORTED = True
                    print(
                        "[Laplace] An op in this model has no forward-mode AD "
                        f"support ({type(err).__name__}: {str(err)[:200]}). "
                        "Using the double-backward JVP instead (same values, "
                        "slower)."
                    )
            if _FORWARD_AD_UNSUPPORTED:
                t_psm, t_rm = _jvp_double_backward(fn, primals, tangents)
            logit_var += t_psm.pow(2)
            reg_var += t_rm.pow(2)
    logit_var /= num_samples
    reg_var /= num_samples

    logvar = output_dict.get("rm_logvar")
    return {
        "classification": _classification_from_logit_moments(
            output_dict["psm"].detach(), logit_var),
        "regression": {
            "mean": output_dict["rm"].detach(),
            "variance": reg_var,
            "std": reg_var.sqrt(),
        },
        "logvar_samples":
            logvar.detach().unsqueeze(0) if logvar is not None else None,
        "classification_samples": None,
        "regression_samples": None,
    }


class _GridSampleFixedGrid(torch.autograd.Function):
    """
    F.grid_sample(x, grid) seen as a function of x only.

    The grid comes from the vehicle poses and has no weights, so the output is
    linear in x: J * t = grid_sample(t, grid). PyTorch has no forward-mode rule
    and no double backward for grid_sample (used by V2X-ViT and V2VNet to warp
    features), so this class adds both.
    """

    @staticmethod
    def forward(x, grid, kwargs):
        return F.grid_sample(x, grid, **kwargs)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, grid, kwargs = inputs
        ctx.save_for_backward(grid)
        ctx.save_for_forward(grid)
        ctx.x_shape = x.shape
        ctx.kwargs = kwargs

    @staticmethod
    def backward(ctx, grad_out):
        grid, = ctx.saved_tensors
        return (_GridSampleAdjoint.apply(grad_out, grid, ctx.x_shape,
                                         ctx.kwargs), None, None)

    @staticmethod
    def jvp(ctx, x_tangent, grid_tangent, _):
        # The caller detaches grid, so it has no tangent.
        grid, = ctx.saved_tensors
        return F.grid_sample(x_tangent, grid, **ctx.kwargs)


class _GridSampleAdjoint(torch.autograd.Function):
    """Transpose (adjoint) of _GridSampleFixedGrid; also linear."""

    @staticmethod
    def forward(grad_out, grid, x_shape, kwargs):
        with torch.enable_grad():
            x0 = grad_out.new_zeros(x_shape, requires_grad=True)
            out = F.grid_sample(x0, grid.detach(), **kwargs)
            grad_x, = torch.autograd.grad(out, x0, grad_out.detach())
        return grad_x

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, grid, x_shape, kwargs = inputs
        ctx.save_for_backward(grid)
        ctx.save_for_forward(grid)
        ctx.x_shape = x_shape
        ctx.kwargs = kwargs

    @staticmethod
    def backward(ctx, grad_grad):
        grid, = ctx.saved_tensors
        return (_GridSampleFixedGrid.apply(grad_grad, grid, ctx.kwargs),
                None, None, None)

    @staticmethod
    def jvp(ctx, g_tangent, grid_tangent, _shape, _kwargs):
        grid, = ctx.saved_tensors
        return _GridSampleAdjoint.apply(g_tangent, grid, ctx.x_shape,
                                        ctx.kwargs)


class _FunctionalWithLinearGridSample:
    """torch.nn.functional, but grid_sample is replaced by _GridSampleFixedGrid."""

    def __getattr__(self, name):
        return getattr(F, name)

    @staticmethod
    def grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                    align_corners=None):
        kwargs = dict(mode=mode, padding_mode=padding_mode,
                      align_corners=align_corners)
        return _GridSampleFixedGrid.apply(x, grid.detach(), kwargs)


@contextlib.contextmanager
def _forward_ad_compatible(model, cav_counts):
    """
    For the duration of a "with" block, replace a few steps that torch.func.jvp
    cannot handle by versions that give exactly the same numbers. The model
    files are not changed, and everything is put back at the end.

    - PointPillarScatter: the in-place write spatial_feature[:, idx] = pillars
      becomes zeros(...).index_copy(1, idx, pillars) (not in place).
    - regroup() of SpatialFusion (F-Cooper), AttFusion (AttFuse) and
      V2VNetFusion (V2VNet): splitting with a tensor of indices becomes
      torch.split with plain Python numbers (cav_counts = number of vehicles
      per sample). torch.func.jvp does not allow reading tensor values.
    - fuse_utils.regroup (used by CoBEVT and V2X-ViT to pad every sample to
      max_cav vehicles): same split with Python numbers, same zero padding and
      mask as the original.
    - F.grid_sample inside torch_transformation_utils.warp_affine (V2X-ViT,
      V2VNet): replaced by _GridSampleFixedGrid.
    If some other operation is still not supported, torch.func.jvp raises an
    error and _linearized_result switches to the double-backward JVP.
    """
    # Find the modules to patch (only those that exist in this model).
    scatter = getattr(model, "scatter", None)
    if type(scatter).__name__ != "PointPillarScatter":
        scatter = None
    fusions = [m for m in model.modules()
               if type(m).__name__ in ("SpatialFusion", "AttFusion", "V2VNetFusion")
               and hasattr(m, "regroup")]

    def scatter_forward(batch_dict):
        # Copy of PointPillarScatter.forward; only the in-place write is changed
        # to index_copy.
        pillar_features = batch_dict["pillar_features"]
        coords = batch_dict["voxel_coords"]
        batch_size = coords[:, 0].max().int().item() + 1
        batch_spatial_features = []
        for batch_idx in range(batch_size):
            batch_mask = coords[:, 0] == batch_idx
            this_coords = coords[batch_mask, :]
            indices = (this_coords[:, 1]
                       + this_coords[:, 2] * scatter.nx
                       + this_coords[:, 3]).type(torch.long)
            pillars = pillar_features[batch_mask, :].t()
            spatial_feature = torch.zeros(
                scatter.num_bev_features,
                scatter.nz * scatter.nx * scatter.ny,
                dtype=pillar_features.dtype,
                device=pillar_features.device,
            ).index_copy(1, indices, pillars)
            batch_spatial_features.append(spatial_feature)
        batch_dict["spatial_features"] = torch.stack(
            batch_spatial_features, 0).view(
            batch_size, scatter.num_bev_features * scatter.nz,
            scatter.ny, scatter.nx)
        return batch_dict

    def regroup(x, record_len):
        # Split the vehicle features into one part per sample, using Python
        # numbers instead of the record_len tensor.
        assert len(cav_counts) == len(record_len)
        return torch.split(x, cav_counts)

    model_module = sys.modules[type(model).__module__]
    original_padded_regroup = getattr(model_module, "regroup", None)
    patch_padded = original_padded_regroup is fuse_utils.regroup

    def padded_regroup(dense_feature, record_len, max_len):
        # Same as fuse_utils.regroup: split per sample, pad with zeros up to
        # max_len vehicles, stack as (B, L, C, H, W); mask 1 = real vehicle.
        assert len(cav_counts) == len(record_len)
        features, mask = [], []
        for feature in torch.split(dense_feature, cav_counts):
            padding = max_len - feature.shape[0]
            mask.append([1] * feature.shape[0] + [0] * padding)
            feature = torch.cat(
                [feature, feature.new_zeros((padding,) + tuple(feature.shape[1:]))], dim=0)
            features.append(feature.reshape(-1, feature.shape[2], feature.shape[3]).unsqueeze(0))
        features = rearrange(torch.cat(features, dim=0), "b (l c) h w -> b l c h w", l=max_len)
        return features, torch.tensor(mask, device=features.device)

    # Put the patches in place. The finally block removes them again, so the
    # model is unchanged afterwards.
    if scatter is not None:
        scatter.forward = scatter_forward
    for fusion in fusions:
        fusion.regroup = regroup
    if patch_padded:
        model_module.regroup = padded_regroup
    torch_transformation_utils.F = _FunctionalWithLinearGridSample()
    try:
        yield
    finally:
        if scatter is not None:
            del scatter.forward
        for fusion in fusions:
            del fusion.regroup
        if patch_padded:
            model_module.regroup = original_padded_regroup
        torch_transformation_utils.F = F


def laplace_forward_linearized(
    laplace_model,
    ego_data,
    num_samples,
    generator,
):
    """
    Linearised predictive for the whole network (--param_scope full).

    Near the trained weights the network is treated as a straight line:
        f(theta) ~ f(theta_MAP) + J (theta - theta_MAP).
    So the mean output is exactly the normal output (detections and AP do not
    change), and the variance is diag(J Sigma J^T). It is estimated with
    num_samples JVPs; one JVP costs about one extra forward pass.

    Why not plain sampling ('sample')? When many weights of the whole network
    are changed at random at the same time, the features break and the
    detections get worse. The linearised version avoids this (Immer et al.,
    AISTATS 2021; Daxberger et al., "Laplace Redux", NeurIPS 2021).

    Parameters
    ----------
    laplace_model : DiagonalLaplace with the posterior already set.
    ego_data : dict, the "ego" part of the test batch.
    num_samples : int, number of JVPs (thesis: 200 for F-Cooper and AttFuse,
        20 for CoBEVT because it is slow).
    generator : torch.Generator for the random directions.
    """
    # Normal forward pass -> mean output (and rm_logvar for VN models).
    model = laplace_model.model
    laplace_model.restore_map_weights()
    with torch.no_grad():
        output_dict = model(ego_data)

    names = laplace_model.param_names
    params = dict(model.named_parameters())
    primals = {n: params[n].detach() for n in names}

    # The detector as a function of the selected weights only (the other
    # weights keep their values). torch.func.jvp needs this form.
    def full(p):
        out = torch.func.functional_call(model, p, (ego_data,))
        return out["psm"], out["rm"]

    cav_counts = [int(n) for n in ego_data["record_len"].tolist()]
    with _forward_ad_compatible(model, cav_counts):
        return _linearized_result(
            full, primals, laplace_model, output_dict, num_samples, generator)


# ==============================================================
# Noise (aleatoric) variance
# ==============================================================

def aleatoric_variance(laplace_result, laplace_model, reg_shape,
                       logvar_min, logvar_max):
    """
    Noise (aleatoric) variance in the rm layout [B, 7*A, H, W].

    Variance-network model: exp(rm_logvar), with the same limits as in
    training (mean over runs if there are several). Other models: noise_var,
    the noise of each box value measured on training data.
    Returns None if neither exists.
    """
    logvar_samples = laplace_result["logvar_samples"]
    if logvar_samples is not None:
        return torch.exp(
            logvar_samples.clamp(logvar_min, logvar_max)
        ).mean(dim=0)

    noise_var = laplace_model.noise_var
    if noise_var is None:
        return None

    # rm channel = anchor * 7 + box value
    n_anchor = reg_shape[1] // 7
    return noise_var.repeat(n_anchor).view(1, -1, 1, 1).expand(reg_shape)


# ==============================================================
# Make a normal OpenCOOD output from the mean
# ==============================================================

def build_bayesian_output(
    laplace_result,
):
    """
    Put the mean output into a normal OpenCOOD dict {"psm": logits,
    "rm": box values}, so the normal OpenCOOD post-processing (score
    threshold, NMS) can make the final boxes.
    """

    mean_probability = (
        laplace_result[
            "classification"
        ][
            "mean_probability"
        ]
    )

    mean_regression = (
        laplace_result[
            "regression"
        ][
            "mean"
        ]
    )

    # OpenCOOD post-processing expects logits in psm, but we have the mean
    # probability p_bar. So we pass logit(p_bar); sigmoid(logit(p_bar)) = p_bar.

    bayesian_psm = probability_to_logit(
        mean_probability
    )

    return {
        "psm":
            bayesian_psm,

        "rm":
            mean_regression,
    }


# ==============================================================
# Evaluation helpers (same as in the MC / VN scripts)
# ==============================================================


def box_centers(box_tensor):
    """Centre of each OpenCOOD corner box [N, 8, 3]."""
    return box_tensor.mean(dim=1).detach().cpu().numpy()


# ==============================================================
# Main
# ==============================================================

def main():
    """Build the posterior, run it on every V2V4Real test frame and write
    eval.yaml and one npz file per frame (see the top of this file)."""

    args = parse_args()

    # The training folder is only read (config and trained weights).
    # All Laplace files go to a separate folder next to it.
    if args.laplace_dir is None:
        args.laplace_dir = args.model_dir.rstrip(os.sep) + "_laplace"

    args.laplace_dir = os.path.abspath(args.laplace_dir)
    os.makedirs(args.laplace_dir, exist_ok=True)

    # Make the output folders now, so nothing is written into the training
    # folder.
    for subdir in ("results", "uncertainty", "npy"):
        os.makedirs(os.path.join(args.laplace_dir, subdir), exist_ok=True)

    print(f"[Laplace] Source model directory: {os.path.abspath(args.model_dir)}")
    print(f"[Laplace] Laplace directory:      {args.laplace_dir}")

    device = resolve_device(
        args.device
    )

    print(
        f"\n[Laplace] Device: {device}"
    )

    # ----------------------------------------------------------
    # Configuration
    # ----------------------------------------------------------

    hypes = load_yaml(
        None,
        args
    )

    # ----------------------------------------------------------
    # Test dataset
    # ----------------------------------------------------------

    print(
        "\n[Laplace] Building evaluation dataset..."
    )

    test_dataset = build_dataset(
        hypes,
        visualize=True,
        train=False,
    )

    if hasattr(
        test_dataset,
        "collate_batch_test",
    ):

        collate_fn = (
            test_dataset.collate_batch_test
        )

    else:

        collate_fn = None

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        shuffle=False,
        pin_memory=(
            device.type == "cuda"
        ),
        drop_last=False,
    )

    # Optional second label set, scored on the same predictions (one pass).
    second_gt = (extra_gt.ExtraGT(hypes, args.extra_gt_dir, args.laplace_dir, test_dataset,
                                  num_workers=args.num_workers)
                 if args.extra_gt_dir else None)

    # ----------------------------------------------------------
    # Trained detector
    # ----------------------------------------------------------

    print(
        "\n[Laplace] Loading MAP detector..."
    )

    model = train_utils.create_model(
        hypes
    )

    model = model.to(
        device
    )

    _, model = train_utils.load_saved_model(
        args.model_dir,
        model,
    )

    model = model.to(
        device
    )

    model.eval()

    # ----------------------------------------------------------
    # Parameter scope
    # ----------------------------------------------------------

    # Default: "glm" for the heads (exact there), "linearized" for anything
    # bigger ("glm" is only exact when the output is linear in the weights).
    param_scope = args.param_scope
    heads_only = param_scope == "heads" and not args.scope_modules
    if args.predictive is None:
        args.predictive = "glm" if heads_only else "linearized"
    if args.predictive == "glm" and not heads_only:
        raise ValueError(
            "--predictive glm is exact only for --param_scope heads; "
            "use --predictive sample."
        )
    torch.manual_seed(args.seed)

    # ----------------------------------------------------------
    # Laplace object
    # ----------------------------------------------------------

    laplace_model = DiagonalLaplace(
        model=model,
        param_scope=param_scope,
        device=device,
        scope_modules=args.scope_modules,
    )

    # ----------------------------------------------------------
    # Load the curvature file
    # ----------------------------------------------------------

    if args.laplace_path is None:

        laplace_path = os.path.join(
            args.laplace_dir,
            "laplace_diag.pt",
        )

    else:

        laplace_path = (
            args.laplace_path
        )

    print(
        "\n[Laplace] Loading curvature:"
    )

    print(
        laplace_path
    )

    laplace_model.load(
        laplace_path
    )

    # ----------------------------------------------------------
    # Build the posterior
    # ----------------------------------------------------------

    if args.prior_precision == "auto":
        prior_precision = laplace_model.optimize_prior_precision(
            alpha=args.alpha,
            per_module=bool(args.prior_per_module),
        )
    else:
        prior_precision = float(args.prior_precision)

    laplace_model.set_posterior(
        alpha=args.alpha,
        prior_precision=prior_precision,
    )

    # Same log-variance limits as in training (only for VN models).
    loss_args = hypes.get("loss", {}).get("args", {})
    logvar_min = loss_args.get("log_var_min", -7.0)
    logvar_max = loss_args.get("log_var_max", 7.0)
    warned_no_aleatoric = False

    print(
        "\n[Laplace] Posterior ready."
    )

    if args.predictive == "glm":
        print("[Laplace] Predictive: exact closed-form (GLM) for the heads")
    elif args.predictive == "linearized":
        print(
            f"[Laplace] Predictive: linearised (GLM), variance from "
            f"{args.num_samples} JVP samples; mean = MAP"
        )
        jvp_generator = torch.Generator(device=device).manual_seed(args.seed)
    else:
        print(
            f"[Laplace] Predictive: Monte Carlo, {args.num_samples} samples"
        )

    # ----------------------------------------------------------
    # Counters for the evaluation
    # ----------------------------------------------------------

    cav_lidar_range = hypes["postprocess"]["anchor_args"]["cav_lidar_range"]
    result_stat = {0.5: {"tp": [], "fp": [], "gt": 0},
                   0.3: {"tp": [], "fp": [], "gt": 0},
                   0.7: {"tp": [], "fp": [], "gt": 0}}

    # Regression ECE + NLL on positive anchors (encoded box values).
    reg_calibration = RegressionCalibrationAccumulator(n_reg_levels=10)
    visualization_npz_dir = os.path.join(args.laplace_dir, "visualization_npz_laplace")
    os.makedirs(visualization_npz_dir, exist_ok=True)

    # ----------------------------------------------------------
    # Loop over the test set
    # ----------------------------------------------------------

    for batch_idx, batch_data in enumerate(
        test_loader
    ):

        batch_data = move_to_device(
            batch_data,
            device,
        )
        if second_gt is not None:
            second_gt.next_frame(batch_data, device)

        ego_data = batch_data[
            "ego"
        ]

        # ------------------------------------------------------
        # Mean and variance of every anchor output
        # ------------------------------------------------------

        if args.predictive == "glm":
            result = laplace_forward_glm(
                laplace_model,
                ego_data,
            )
        elif args.predictive == "linearized":
            result = laplace_forward_linearized(
                laplace_model,
                ego_data,
                args.num_samples,
                jvp_generator,
            )
        else:
            result = laplace_forward(
                laplace_model,
                ego_data,
                args.num_samples,
            )

        # ------------------------------------------------------
        # Mean output in normal OpenCOOD format
        # ------------------------------------------------------

        bayesian_output = (
            build_bayesian_output(
                result
            )
        )

        # ------------------------------------------------------
        # Uncertainty tensors
        # ------------------------------------------------------

        cls_variance = result[
            "classification"
        ][
            "variance"
        ]

        predictive_entropy = result[
            "classification"
        ][
            "predictive_entropy"
        ]

        mutual_information = result[
            "classification"
        ][
            "mutual_information"
        ]

        epistemic_reg_variance = result[
            "regression"
        ][
            "variance"
        ]

        # Total variance = model part (Laplace) + noise part.
        # This is the variance that ECE and NLL score.
        reg_variance = epistemic_reg_variance
        if args.regression_variance == "total":
            aleatoric = aleatoric_variance(
                result, laplace_model, epistemic_reg_variance.shape,
                logvar_min, logvar_max,
            )
            if aleatoric is not None:
                reg_variance = epistemic_reg_variance + aleatoric
            elif not warned_no_aleatoric:
                print(
                    "[Laplace] WARNING: no aleatoric variance available "
                    "(old curvature file) -> using epistemic only."
                )
                warned_no_aleatoric = True

        # ------------------------------------------------------
        # Regression ECE + NLL against the encoded targets of positive anchors.
        # ------------------------------------------------------
        reg_calibration.update(
            reg_mean=result["regression"]["mean"],
            reg_var=reg_variance,
            batch_data=batch_data,
        )
        if second_gt is not None:
            second_gt.update_calibration(result["regression"]["mean"], reg_variance)

        # ------------------------------------------------------
        # Normal OpenCOOD post-processing of the mean output
        # ------------------------------------------------------
        # The variance goes through the same score threshold / NMS / range filter
        # as the boxes, so each final box keeps the variance of its anchor (same
        # as inference_vn.py). Boxes and scores are the same as post_process gives.
        output_dict_mean = {"ego": dict(bayesian_output, rm_var=reg_variance)}
        pred_box_tensor, pred_score, pred_var_tensor, gt_box_tensor = \
            test_dataset.post_process_with_variance(batch_data, output_dict_mean)

        # ------------------------------------------------------
        # One npz file per frame, for plot_heatmap.py
        # ------------------------------------------------------
        pcd = batch_data["ego"].get("origin_lidar", [np.empty((0, 4), dtype=np.float32)])[0]
        if torch.is_tensor(pcd):
            pcd = pcd.detach().cpu().numpy()
        pred_np = (pred_box_tensor.detach().cpu().numpy()
                   if pred_box_tensor is not None else np.empty((0, 8, 3), dtype=np.float32))
        gt_np = (gt_box_tensor.detach().cpu().numpy()
                 if gt_box_tensor is not None else np.empty((0, 8, 3), dtype=np.float32))
        score_np = (pred_score.detach().cpu().numpy()
                    if pred_score is not None else np.empty((0,), dtype=np.float32))
        np.savez_compressed(
            os.path.join(visualization_npz_dir, f"{batch_idx:05d}.npz"),
            method=np.asarray("Diagonal Laplace"),
            pcd=np.asarray(pcd),
            gt_boxes=gt_np,
            pred_boxes=pred_np,
            pred_scores=score_np,
            classification_uncertainty=mutual_information.detach().cpu().numpy(),
            mutual_information=mutual_information.detach().cpu().numpy(),
            predictive_entropy=predictive_entropy.detach().cpu().numpy(),
            cls_variance=cls_variance.detach().cpu().numpy(),
            **({"cls_logit_variance": result["classification"]
                ["logit_variance"].detach().cpu().numpy()}
               if "logit_variance" in result["classification"] else {}),
            regression_uncertainty=reg_variance.detach().cpu().numpy(),
            reg_variance=reg_variance.detach().cpu().numpy(),
            epistemic_reg_variance=epistemic_reg_variance.detach().cpu().numpy(),
            cav_lidar_range=np.asarray(cav_lidar_range, dtype=np.float32),
            num_samples=np.asarray(
                args.num_samples if args.predictive != "glm" else 0,
                dtype=np.int32),
            predictive=np.asarray(args.predictive),
        )

        # ------------------------------------------------------
        # AP / TP / FP at IoU 0.3, 0.5 and 0.7 (same as baseline / VN / MC).
        # ------------------------------------------------------
        for thr in (0.5, 0.3, 0.7):
            eval_utils.caluclate_tp_fp(
                pred_box_tensor, pred_score, gt_box_tensor, result_stat, thr
            )
        if second_gt is not None:
            second_gt.score(pred_box_tensor, pred_score)

        if batch_idx % 50 == 0:
            print(
                f"[Laplace] Processed {batch_idx + 1}/{len(test_loader)}"
            )

    eval_utils.eval_final_results(result_stat, args.laplace_dir,
                                  reg_calibration.summary())
    if second_gt is not None:
        second_gt.finish()

    print(
        "\n[Laplace] Inference complete."
    )


if __name__ == "__main__":
    main()