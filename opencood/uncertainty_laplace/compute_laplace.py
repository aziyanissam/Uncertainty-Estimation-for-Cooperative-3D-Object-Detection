"""
Compute the Laplace curvature of a trained detector (step 1 of 2).

What it does:
1. Loads a trained OpenCOOD model.
2. Loads the TRAINING data (OPV2V train).
3. Chooses the weights that get uncertainty ("--param_scope").
4. Computes the curvature F of these weights: the exact GGN for the
   heads, or the sampled Fisher for bigger scopes.
5. Saves the trained weights and F to a file.

F only depends on the trained model and the training data, so this is done
once per model and scope. Step 2, inference_laplace.py, reads the file,
builds the posterior and tests on V2V4Real.

Usage
-----
    # last layer (cls_head + reg_head), exact GGN
    python opencood/uncertainty_laplace/compute_laplace.py \
        --model_dir opencood/logs/<run> --param_scope heads

    # whole network, sampled Fisher (one fake label per frame)
    python opencood/uncertainty_laplace/compute_laplace.py \
        --model_dir opencood/logs/<run> --param_scope full

Output
------
<model_dir>_laplace/laplace_diag.pt (see DiagonalLaplace.save).
The training folder itself is never changed.
"""

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------
# Let Python find the project when this file is run directly.
# ---------------------------------------------------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(
    os.path.join(CURRENT_DIR, "..", "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils
from opencood.uncertainty_laplace.diagonal_laplace import DiagonalLaplace


# ---------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------

def parse_args():
    """Read the command-line options (see the help text of each one)."""

    parser = argparse.ArgumentParser(
        description=(
            "Compute diagonal curvature for "
            "Laplace approximation of an OpenCOOD detector."
        )
    )

    parser.add_argument(
        "--model_dir",
        required=True,
        type=str,
        help=(
            "Directory containing the trained OpenCOOD model "
            "and configuration."
        ),
    )

    parser.add_argument(
        "--laplace_dir",
        default=None,
        type=str,
        help=(
            "Directory for all Laplace-generated artifacts. "
            "Default: <model_dir>_laplace"
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        type=str,
        help=(
            "Output path for the saved Laplace curvature. "
            "Default: <laplace_dir>/laplace_diag.pt"
        ),
    )

    parser.add_argument(
        "--param_scope",
        default="heads",
        choices=[
            "heads",
            "full",
        ],
        help=(
            "Parameters included in the Laplace approximation "
            "(BatchNorm never included). "
            "'heads': cls_head and reg_head (last layer). "
            "'full': the entire detector."
        ),
    )
    parser.add_argument(
        "--scope_modules",
        default=None,
        type=str,
        help=(
            "Comma-separated module prefixes that override --param_scope, "
            "e.g. 'shrink_conv,cls_head,reg_head'. "
            "Use the same value in inference_laplace.py."
        ),
    )

    parser.add_argument(
        "--max_batches",
        default=None,
        type=int,
        help=(
            "Maximum number of training batches used for "
            "curvature estimation. By default all batches are used."
        ),
    )

    parser.add_argument(
        "--curvature",
        default=None,
        choices=["ggn", "sampled_fisher"],
        help=(
            "'ggn': exact diagonal generalized Gauss-Newton, heads only "
            "(default for --param_scope heads). 'sampled_fisher': diagonal "
            "Fisher with labels sampled from the model, any scope (default "
            "otherwise); unbiased estimate of the same GGN."
        ),
    )

    parser.add_argument(
        "--fisher_samples",
        default=1,
        type=int,
        help="Label samples per frame for --curvature sampled_fisher.",
    )

    parser.add_argument(
        "--noise_frames",
        default=500,
        type=int,
        help=(
            "Random training frames for the regression-noise pre-pass "
            "(--curvature sampled_fisher)."
        ),
    )

    parser.add_argument(
        "--seed",
        default=0,
        type=int,
        help="Seed for label sampling (--curvature sampled_fisher).",
    )

    parser.add_argument(
        "--train_dataset",
        default="opv2v",
        type=str,
        help=(
            "Value of the config 'dataset' field used for the curvature pass. "
            "The model was trained on OPV2V, but its config.yaml may already "
            "be edited to v2v4real for testing; 'opv2v' switches the dataset "
            "code back to the simulation (training) coordinate handling."
        ),
    )

    parser.add_argument(
        "--num_workers",
        default=4,
        type=int,
        help="Number of DataLoader workers.",
    )

    parser.add_argument(
        "--device",
        default=None,
        type=str,
        help=(
            "Device, e.g. 'cuda', 'cuda:0', or 'cpu'. "
            "Default: CUDA when available."
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------

def resolve_device(device_argument):
    """Use the given device; else CUDA if there is a GPU; else CPU."""

    if device_argument is not None:
        return torch.device(device_argument)

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ---------------------------------------------------------------------
# Move a nested OpenCOOD batch to the device
# ---------------------------------------------------------------------

def move_to_device(data, device):
    """Move every tensor inside a nested dict / list / tuple (an OpenCOOD
    batch) to the device. Other values are returned as they are."""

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


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    """Load the trained model, compute F on the training data and save it
    (steps 1-5 at the top of this file)."""

    args = parse_args()

    # Do not write into the training folder. All Laplace files go to a
    # separate "<model_dir>_laplace" folder by default.
    if args.laplace_dir is None:
        args.laplace_dir = args.model_dir.rstrip(os.sep) + "_laplace"

    args.laplace_dir = os.path.abspath(args.laplace_dir)
    os.makedirs(args.laplace_dir, exist_ok=True)

    print(f"[Laplace] Source model directory: {os.path.abspath(args.model_dir)}")
    print(f"[Laplace] Output directory:       {args.laplace_dir}")

    device = resolve_device(
        args.device
    )

    print(
        f"\n[Laplace] Device: {device}"
    )

    # -------------------------------------------------------------
    # Load configuration
    # -------------------------------------------------------------

    hypes = load_yaml(
        None,
        args
    )

    # F must come from the TRAINING data, so read the data with the training
    # (OPV2V) settings, even if config.yaml was changed for testing.
    if hypes.get("dataset") != args.train_dataset:
        print(
            f"[Laplace] config dataset '{hypes.get('dataset')}' -> "
            f"'{args.train_dataset}' for the curvature pass"
        )
        hypes["dataset"] = args.train_dataset
    print(f"[Laplace] Training data: {hypes['root_dir']}")

    # -------------------------------------------------------------
    # Build the TRAINING dataset
    # -------------------------------------------------------------
    #
    # F is computed on training data, at the trained weights.
    # -------------------------------------------------------------

    print(
        "\n[Laplace] Building training dataset..."
    )

    train_dataset = build_dataset(
        hypes,
        visualize=False,
        train=True,
    )

    # F is summed frame by frame (one frame per batch).
    batch_size = 1

    print(
        f"[Laplace] Batch size: {batch_size} (per-example gradients)"
    )

    # OpenCOOD datasets have their own function to build a batch.

    if hasattr(
        train_dataset,
        "collate_batch_train",
    ):

        collate_fn = (
            train_dataset.collate_batch_train
        )

    else:

        collate_fn = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        shuffle=False,
        pin_memory=(
            device.type == "cuda"
        ),
        drop_last=False,
    )

    print(
        f"[Laplace] Training batches: "
        f"{len(train_loader)}"
    )

    # -------------------------------------------------------------
    # Create model
    # -------------------------------------------------------------

    print(
        "\n[Laplace] Creating model..."
    )

    model = train_utils.create_model(
        hypes
    )

    model = model.to(
        device
    )

    # -------------------------------------------------------------
    # Load the trained weights
    # -------------------------------------------------------------

    print(
        "\n[Laplace] Loading trained checkpoint..."
    )

    _, model = train_utils.load_saved_model(
        args.model_dir,
        model,
    )

    model = model.to(
        device
    )

    model.eval()

    print(
        "[Laplace] MAP model loaded."
    )

    # -------------------------------------------------------------
    # Choose which weights get uncertainty
    # -------------------------------------------------------------

    # Default curvature: the exact GGN only works for the 1x1-conv heads;
    # bigger scopes use the sampled Fisher.
    param_scope = args.param_scope
    heads_only = param_scope == "heads" and not args.scope_modules
    if args.curvature is None:
        args.curvature = "ggn" if heads_only else "sampled_fisher"

    print(
        f"\n[Laplace] Parameter scope: "
        f"{args.param_scope}"
    )

    # -------------------------------------------------------------
    # Create the Laplace object
    # -------------------------------------------------------------

    laplace_model = DiagonalLaplace(
        model=model,
        param_scope=param_scope,
        device=device,
        scope_modules=args.scope_modules,
    )

    # -------------------------------------------------------------
    # Count the selected weights
    # -------------------------------------------------------------

    selected_parameter_count = sum(
        parameter.numel()
        for name, parameter
        in model.named_parameters()
        if name in laplace_model.param_names
    )

    total_parameter_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    print(
        "\n[Laplace] Selected parameters: "
        f"{selected_parameter_count:,}"
    )

    print(
        "[Laplace] Total model parameters: "
        f"{total_parameter_count:,}"
    )

    print(
        "[Laplace] Laplace fraction: "
        f"{100.0 * selected_parameter_count / total_parameter_count:.4f}%"
    )

    # -------------------------------------------------------------
    # Compute the curvature F
    # -------------------------------------------------------------

    def to_device_fn(batch):

        return move_to_device(
            batch,
            device
        )

    # The log-variance limits of variance-network models come from the loss
    # config, so F uses the same variance as training.
    # n_data = number of training frames (F is a sum over them).
    loss_args = hypes.get("loss", {}).get("args", {})
    print(f"[Laplace] Curvature: {args.curvature}")
    if args.curvature == "ggn":
        if args.param_scope != "heads":
            raise ValueError("--curvature ggn supports --param_scope heads only")
        laplace_model.fit_ggn_diag(
            train_loader=train_loader,
            to_device_fn=to_device_fn,
            max_batches=args.max_batches,
            n_data=len(train_dataset),
            logvar_min=loss_args.get("log_var_min", -7.0),
            logvar_max=loss_args.get("log_var_max", 7.0),
        )
    else:
        laplace_model.fit_sampled_fisher_diag(
            train_loader=train_loader,
            to_device_fn=to_device_fn,
            max_batches=args.max_batches,
            n_data=len(train_dataset),
            n_samples=args.fisher_samples,
            noise_frames=args.noise_frames,
            logvar_min=loss_args.get("log_var_min", -7.0),
            logvar_max=loss_args.get("log_var_max", 7.0),
            seed=args.seed,
        )

    # -------------------------------------------------------------
    # Where to save
    # -------------------------------------------------------------

    if args.output is None:

        output_path = os.path.join(
            args.laplace_dir,
            "laplace_diag.pt",
        )

    else:

        output_path = args.output

    output_directory = os.path.dirname(
        os.path.abspath(
            output_path
        )
    )

    os.makedirs(
        output_directory,
        exist_ok=True,
    )

    # -------------------------------------------------------------
    # Save
    # -------------------------------------------------------------

    laplace_model.save(
        output_path
    )

    print(
        "\n============================================"
    )

    print(
        "Laplace curvature computation complete."
    )

    print(
        f"Saved to:\n{output_path}"
    )

    print(
        "============================================\n"
    )


# ---------------------------------------------------------------------

if __name__ == "__main__":
    main()