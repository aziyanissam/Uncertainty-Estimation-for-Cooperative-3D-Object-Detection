"""
Diagonal Laplace approximation for OpenCOOD 3D detectors.

The idea in short
-----------------
After training we have ONE set of weights, called theta_MAP. The Laplace
approximation says: the "good" weights lie in a small Gaussian cloud around
theta_MAP. We use a diagonal Gaussian, so every weight gets its own
standard deviation (std):

    weight_i ~ N(theta_MAP_i, sigma_i^2),   sigma_i^2 = alpha / (F_i + P0)

    F_i    how strongly the training loss reacts to weight i ("curvature").
           Large F_i -> the data fixes this weight well -> small sigma_i.
           F is summed over all training frames.
    P0     prior precision. It keeps sigma_i finite when F_i is ~0.
           We choose it from the training data (optimize_prior_precision).
    alpha  scales all variances. 1 = normal Laplace, 0 = no uncertainty.

If we draw weights from this cloud and run the detector, the outputs change
a little. How much they change is the epistemic (model) uncertainty.

Which weights get a std ("scope")
---------------------------------
    "heads" : only the two last layers, cls_head and reg_head
              ("last layer" in the thesis tables).
    "full"  : all weights of the network. BatchNorm is always left out.

How F is computed
-----------------
    fit_ggn_diag             exact formula, only for "heads".
    fit_sampled_fisher_diag  random estimate, works for any scope.
Both treat the class score as a Bernoulli (yes / no) output and the 7 box
values of positive anchors as Gaussian outputs.

The laplace-torch library is used to store the posterior and to draw
weight samples (see set_posterior).

How to use it (see tools/compute_laplace.py and tools/inference_laplace.py)
---------------------------------------------------------------------------
    lap = DiagonalLaplace(model, param_scope="heads")
    lap.fit_ggn_diag(train_loader, to_device)     # once, on OPV2V train
    lap.save("laplace_curvature.pth")
    ...
    lap.load("laplace_curvature.pth")
    p0 = lap.optimize_prior_precision(alpha=1.0)
    lap.set_posterior(alpha=1.0, prior_precision=p0)
    out = lap.predict_raw(ego_data, T=10)         # T runs with random weights

Tensor shapes used in this file
-------------------------------
    psm : [B, A, H, W]   class score (logit) of each anchor.
                         B = batch, A = anchors per BEV cell, H x W = BEV grid.
    rm  : [B, 7A, H, W]  box values of each anchor. Channel = a * 7 + d,
                         d = 0..6 is [x, y, z, h, w, l, yaw] (encoded).
"""
import torch
import torch.nn as nn
from torch.nn.utils import vector_to_parameters

from laplace import Laplace as TorchLaplace


# Named scopes. Each scope is a list of module names; a weight is selected
# when its name starts with one of them. BatchNorm weights are never used.
#   heads: only cls_head and reg_head (the last layer)
#   full : every weight (backbone, fusion, heads)
SCOPES = {
    "heads": ("cls_head", "reg_head"),
    "full": "full",
}

# resolve_scope() also allows a custom list of modules
# (e.g. "shrink_conv,cls_head,reg_head").
def resolve_scope(model, param_scope, scope_modules=None):
    """
    Turn a scope name into the list of module names it selects.

    Parameters
    ----------
    model : nn.Module
        The detector. Not used now; kept for custom scopes.
    param_scope : str or tuple of str
        "heads", "full", or a tuple of module names.
    scope_modules : str or list of str, optional
        Module names separated by commas, e.g. "shrink_conv,cls_head,reg_head".
        If given, it is used instead of param_scope.

    Returns
    -------
    tuple of str, or "full"
        A weight is selected when its name starts with "<module name>.".
        "full" selects every weight.
    """
    if scope_modules:
        if isinstance(scope_modules, str):
            scope_modules = [s.strip() for s in scope_modules.split(",") if s.strip()]
        return tuple(scope_modules)
    if isinstance(param_scope, str) and param_scope in SCOPES:
        return SCOPES[param_scope]
    return param_scope


class DiagonalLaplace:
    """
    Gives a trained OpenCOOD detector a diagonal Laplace posterior over its
    weights, and runs the detector with random weights from it.

    Steps
    -----
    1. Load the trained model.
    2. Create DiagonalLaplace(model).
    3. Compute F on TRAINING data: fit_ggn_diag(...) for "heads",
       fit_sampled_fisher_diag(...) for any scope.
    4. save(...).
    5. set_posterior(alpha, prior_precision).
    6. Run inference with random weights.

    The model is never trained here (no optimizer step).

    Main attributes
    ---------------
    model           the detector. Only the selected weights have
                    requires_grad=True; all others are frozen.
    param_names     names of the selected weights, in a fixed order. Every
                    flat vector (F, std, weight sample) uses this order.
    theta_map       {name: tensor} copy of the trained weights.
    fisher_diag     {name: tensor} curvature F, same shapes as the weights.
    sigma           {name: tensor} posterior std sqrt(alpha / (F + P0)).
    alpha           scale of all variances.
    prior_precision P0: one number, or {module name: P0}.
    n_data          number of training frames that F is summed over.
    noise_var       [7] noise variance of the box values
                    [x, y, z, h, w, l, sin(dyaw)], measured on training data.
                    At test time it is added as the aleatoric (data) part
                    for models that have no variance head.
    """

    def __init__(
        self,
        model: nn.Module,
        param_scope=("cls_head", "reg_head"),
        device="cuda",
        scope_modules=None,
    ):
        """
        Choose the weights that get a std and make empty storage for F.

        Parameters
        ----------
        model : nn.Module
            The trained detector.
        param_scope : str or tuple
            "heads", "full" or a tuple of module names (see resolve_scope).
        device : str
            Where the model and all tensors live, e.g. "cuda".
        scope_modules : str, optional
            Module names separated by commas; used instead of param_scope.
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()

        param_scope = resolve_scope(self.model, param_scope, scope_modules)

        # First switch off gradients for ALL weights. Below we switch them on
        # again only for the selected weights.
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Names of all BatchNorm weights (these are never selected).
        bn_params = {
            f"{mod_name}.{p_name}"
            for mod_name, mod in self.model.named_modules()
            if isinstance(mod, nn.modules.batchnorm._BatchNorm)
            for p_name, _ in mod.named_parameters(recurse=False)
        }

        # Go through every weight and decide if it is selected.
        self.param_names = []

        for name, p in self.model.named_parameters():

            if name in bn_params:
                selected = False
            elif param_scope == "full":
                selected = True
            else:
                selected = any(
                    name.startswith(scope + ".") for scope in param_scope
                )

            if selected:
                p.requires_grad_(True)
                self.param_names.append(name)

        if len(self.param_names) == 0:
            raise ValueError(
                f"No parameters matched param_scope={param_scope}"
            )

        # Print the selected weights.
        print("\n[Laplace] Selected parameters:")

        for name in self.param_names:
            print("   ", name)

        # Keep a copy of the trained weights. Sampling changes the model weights,
        # and this copy is used to put them back.
        self.theta_map = {
            name: p.detach().clone()
            for name, p in self.model.named_parameters()
            if name in self.param_names
        }

        # Space for the curvature F: one zero tensor per selected weight.
        self.fisher_diag = {
            name: torch.zeros_like(p)
            for name, p in self.model.named_parameters()
            if name in self.param_names
        }

        # Posterior settings; they are set later by set_posterior().
        self.sigma = None
        self.alpha = None
        self.prior_precision = None
        self._torch_laplace = None

        # n_data: number of training frames F is summed over.
        # noise_var: noise variance of the 7 box values, from training data.
        self.n_data = None
        self.noise_var = None

    # ---------------------------------------------------------
    # Exact curvature (GGN) for the two last layers (1x1 convolutions)
    # ---------------------------------------------------------

    @torch.no_grad()
    def fit_ggn_diag(
        self,
        train_loader,
        to_device_fn,
        max_batches=None,
        n_data=None,
        logvar_min=-7.0,
        logvar_max=7.0,
    ):
        """
        Compute the exact diagonal curvature F (the "GGN") of cls_head and
        reg_head, summed over the training set.

        Why it is exact and cheap: cls_head and reg_head are 1x1 convolutions,
        so each output is just  weight * input feature + bias.  Then for output
        channel o and input channel c

            F[o, c]     = sum over frames and BEV cells of  L_o * x_c^2
            F_bias[o]   = sum over frames and BEV cells of  L_o

        x_c is the input feature of the head. L_o says how sharp the loss is for
        that output:
            class score: L = p * (1 - p), p = sigmoid(score). Used on positive and
                         negative anchors; "ignored" anchors are skipped.
            box values : L = 1 / sigma^2, only on positive anchors. sigma^2 is the
                         predicted variance (variance-network models) or the
                         training noise noise_var (other models).

        We do not use the plain gradient of the focal loss: at the trained
        weights it is almost zero for the many easy anchors, so it would say
        "no uncertainty". The GGN does not have this problem
        (Daxberger et al., "Laplace Redux", NeurIPS 2021).

        Parameters
        ----------
        train_loader : DataLoader
            OPV2V training data. Any batch size works.
        to_device_fn : callable
            Moves a batch to self.device.
        max_batches : int, optional
            Stop early after this many batches (for quick tests).
        n_data : int, optional
            Size of the full training set. If only part of it was used, F is
            scaled by n_data / n_batches. Default: number of used batches.
        logvar_min, logvar_max : float
            Limits for the predicted log-variance; same as in training.

        Result
        ------
        Fills self.fisher_diag, self.noise_var and self.n_data, and sets
        self.curvature_type = "ggn".
        """
        # Check that the heads are really 1x1 convolutions (needed for the formula).
        head_names = {"cls_head", "reg_head"}
        modules = dict(self.model.named_modules())
        for h in head_names:
            if h not in modules:
                raise ValueError(f"model has no module '{h}'")
            w = modules[h].weight
            if w.dim() != 4 or w.shape[-1] != 1 or w.shape[-2] != 1:
                raise ValueError(f"{h} is not a 1x1 conv; GGN closed form needs it")
        for name in self.param_names:
            if name.split(".")[0] not in head_names:
                raise ValueError("fit_ggn_diag supports param_scope='heads' only")

        # Save the input feature map of each head during the forward pass.
        # For a 1x1 convolution this input is all we need for the formula,
        # so no backward pass is needed.
        feats = {}
        hooks = [
            modules[h].register_forward_hook(
                lambda m, inp, out, h=h: feats.__setitem__(h, inp[0].detach())
            )
            for h in head_names
        ]

        print("\n[Laplace] Computing diagonal GGN curvature...")
        self.model.eval()

        # Running sums in float64 (we add up a very large number of anchors).
        # cls_w: [A, C]   cls_b: [A]   reg_w: [7A, C]   reg_b: [7A]
        cls_w = torch.zeros_like(self.fisher_diag["cls_head.weight"]).squeeze(-1).squeeze(-1).double()
        cls_b = torch.zeros(cls_w.shape[0], device=self.device, dtype=torch.float64)
        reg_w = torch.zeros_like(self.fisher_diag["reg_head.weight"]).squeeze(-1).squeeze(-1).double()
        reg_b = torch.zeros(reg_w.shape[0], device=self.device, dtype=torch.float64)

        # Sum of squared errors per box value, used to get noise_var.
        resid_sq_sum = torch.zeros(7, device=self.device, dtype=torch.float64)
        resid_count = 0
        heteroscedastic = None   # True if the model predicts its own variance
        n_batches = 0

        try:
            for batch_idx, batch_data in enumerate(train_loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break

                ego_data = to_device_fn(batch_data)["ego"]
                out = self.model(ego_data)
                label_dict = ego_data["label_dict"]

                psm = out["psm"]                       # [B, A, H, W]
                rm = out["rm"]                         # [B, 7A, H, W]
                B, A, H, W = psm.shape
                x2_cls = feats["cls_head"].double().pow(2)   # [B, C, H, W]
                x2_reg = feats["reg_head"].double().pow(2)

                # Anchor labels come as [B, H, W, A]; change them to [B, A, H, W].
                # pos = anchor matches a ground-truth box, neg = background,
                # neither = ignored.
                pos = label_dict["pos_equal_one"].reshape(B, H, W, A).permute(0, 3, 1, 2) > 0
                neg = label_dict["neg_equal_one"].reshape(B, H, W, A).permute(0, 3, 1, 2) > 0

                # ---- class score ----
                # L = p (1 - p). Add L * x^2 over the batch and all BEV cells.
                p = torch.sigmoid(psm).double()
                lam_cls = p * (1 - p) * (pos | neg).double()          # [B, A, H, W]
                cls_w += torch.einsum("bahw,bchw->ac", lam_cls, x2_cls)
                cls_b += lam_cls.sum(dim=(0, 2, 3))

                # ---- box values (positive anchors only) ----
                # L = 1 / sigma^2. Each anchor has 7 channels in a row, so the
                # positive mask is repeated 7 times.
                pos_o = pos.repeat_interleave(7, dim=1).double()      # [B, 7A, H, W]
                if "rm_logvar" in out:
                    heteroscedastic = True
                    prec = torch.exp(
                        -out["rm_logvar"].clamp(logvar_min, logvar_max)
                    ).double()
                    lam_reg = pos_o * prec
                else:
                    heteroscedastic = False
                    lam_reg = pos_o        # divided by noise variance at the end
                reg_w += torch.einsum("bohw,bchw->oc", lam_reg, x2_reg)
                reg_b += lam_reg.sum(dim=(0, 2, 3))

                # ---- errors of the trained model -> noise_var ----
                # Error = prediction - target on positive anchors. For yaw we use
                # sin(error), the same as the training loss.
                rm_flat = rm.permute(0, 2, 3, 1).reshape(-1, 7)
                tgt = label_dict["targets"].reshape(-1, 7)
                pmask = label_dict["pos_equal_one"].reshape(-1) > 0
                if pmask.any():
                    resid = rm_flat[pmask] - tgt[pmask]
                    resid[:, 6] = torch.sin(resid[:, 6])
                    resid = resid[torch.isfinite(resid).all(dim=1)]
                    resid_sq_sum += resid.double().pow(2).sum(dim=0)
                    resid_count += resid.shape[0]

                n_batches += 1
                if n_batches % 500 == 0:
                    print(f"[Laplace] GGN batch={n_batches}")
        finally:
            for hk in hooks:
                hk.remove()

        if n_batches == 0:
            raise RuntimeError("No batches were processed while computing GGN.")

        # noise_var[d] = mean squared error of box value d.
        self.noise_var = (resid_sq_sum / max(resid_count, 1)).float()
        if not heteroscedastic:
            # Models without a variance head: L = 1 / noise_var[d] is the same for
            # every anchor, so it is applied here, once, per channel.
            inv_noise = (1.0 / self.noise_var.double().clamp_min(1e-8))
            n_anchor = reg_w.shape[0] // 7
            inv_noise = inv_noise.repeat(n_anchor)            # channel = a*7 + d
            reg_w *= inv_noise[:, None]
            reg_b *= inv_noise

        # F is a SUM over the training set. If only part of the set was used,
        # scale it up. Then give each tensor its weight shape back.
        self.n_data = int(n_data) if n_data is not None else n_batches
        scale = self.n_data / n_batches
        shapes = {n: self.fisher_diag[n].shape for n in self.fisher_diag}
        self.fisher_diag = {
            "cls_head.weight": (cls_w * scale).float().view(shapes["cls_head.weight"]),
            "cls_head.bias": (cls_b * scale).float().view(shapes["cls_head.bias"]),
            "reg_head.weight": (reg_w * scale).float().view(shapes["reg_head.weight"]),
            "reg_head.bias": (reg_b * scale).float().view(shapes["reg_head.bias"]),
        }
        self.curvature_type = "ggn"

        print(
            f"\n[Laplace] GGN summed over {n_batches} batches "
            f"(scaled to n_data={self.n_data}); regression noise: "
            f"{'predicted exp(rm_logvar)' if heteroscedastic else 'homoscedastic'}"
        )
        print(
            "[Laplace] Observation noise variance [x,y,z,h,w,l,sin(yaw)]:",
            [round(v, 6) for v in self.noise_var.tolist()]
        )
        self.print_fisher_statistics()

    # ---------------------------------------------------------
    # Random ("sampled") Fisher estimate, for any scope
    # ---------------------------------------------------------

    def _estimate_noise_var(self, dataset, collate_fn, to_device_fn,
                            n_frames, seed=0):
        """
        Measure the noise variance of the 7 box values on training data.

        It is the mean squared error of the trained model on positive anchors,
        using n_frames random training frames (yaw: sin of the error).
        fit_sampled_fisher_diag needs this number BEFORE its main loop.

        Returns
        -------
        torch.Tensor [7]
            Variance of [x, y, z, h, w, l, sin(dyaw)] (encoded values).
        """
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(dataset), generator=g)[:n_frames].tolist()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, idx), batch_size=1,
            shuffle=False, num_workers=4, collate_fn=collate_fn)
        sq = torch.zeros(7, device=self.device, dtype=torch.float64)
        count = 0
        with torch.no_grad():
            for batch_data in loader:
                ego = to_device_fn(batch_data)["ego"]
                out = self.model(ego)
                ld = ego["label_dict"]
                rm = out["rm"].permute(0, 2, 3, 1).reshape(-1, 7)
                tgt = ld["targets"].reshape(-1, 7)
                pos = ld["pos_equal_one"].reshape(-1) > 0
                if pos.any():
                    r = rm[pos] - tgt[pos]
                    r[:, 6] = torch.sin(r[:, 6])
                    r = r[torch.isfinite(r).all(dim=1)]
                    sq += r.double().pow(2).sum(dim=0)
                    count += r.shape[0]
        return (sq / max(count, 1)).float()

    def fit_sampled_fisher_diag(
        self,
        train_loader,
        to_device_fn,
        max_batches=None,
        n_data=None,
        n_samples=1,
        noise_frames=500,
        logvar_min=-7.0,
        logvar_max=7.0,
        seed=0,
    ):
        """
        Estimate the diagonal curvature F for ANY scope by random sampling
        (the "standard Fisher" of Yun & Liu, CoRL 2022).

        For each training frame:
          1. run the model,
          2. draw fake labels from the model's own prediction
             (class: Bernoulli(p); box: Gaussian around the prediction),
          3. compute the loss for these fake labels and its gradient,
          4. add gradient^2 to F.

        Same likelihood as fit_ggn_diag: Bernoulli for the class score on positive
        and negative anchors, Gaussian for the box values on positive anchors
        (variance = predicted variance, or noise_var).

        Why this works: because the labels come from the model, on average the
        squared gradient equals the exact curvature (GGN). So the estimate is
        unbiased. It also does not drop to zero at the trained weights, unlike the
        plain gradient of the training loss.
        Cost: one forward pass and n_samples backward passes per frame.

        Parameters
        ----------
        train_loader : DataLoader
            Training data with batch_size=1 (one gradient per frame).
        to_device_fn : callable
            Moves a batch to self.device.
        max_batches : int, optional
            Stop early after this many frames.
        n_data : int, optional
            Size of the full training set (to scale F if only part was used).
        n_samples : int
            Fake labels per frame. The thesis uses 1.
        noise_frames : int
            Frames used to measure noise_var first.
        logvar_min, logvar_max : float
            Limits for the predicted log-variance.
        seed : int
            Random seed.

        Result
        ------
        Fills self.fisher_diag, self.noise_var and self.n_data, and sets
        self.curvature_type = "sampled_fisher(T=...)".
        """
        if getattr(train_loader, "batch_size", 1) != 1:
            raise ValueError("fit_sampled_fisher_diag needs batch_size=1.")

        self.model.eval()
        gen = torch.Generator(device=self.device).manual_seed(seed)

        # We need the noise variance before sampling fake box labels.
        noise_var = self._estimate_noise_var(
            train_loader.dataset, train_loader.collate_fn, to_device_fn,
            noise_frames, seed=seed)
        print("[Laplace] Pre-pass noise variance [x,y,z,h,w,l,sin(yaw)] "
              f"({noise_frames} random frames):",
              [round(v, 6) for v in noise_var.tolist()])

        fisher = {n: torch.zeros_like(self.fisher_diag[n], dtype=torch.float64)
                  for n in self.param_names}
        params = dict(self.model.named_parameters())
        resid_sq_sum = torch.zeros(7, device=self.device, dtype=torch.float64)
        resid_count = 0
        heteroscedastic = None
        n_batches = 0

        print(f"\n[Laplace] Computing sampled diagonal Fisher "
              f"({n_samples} label sample(s) per frame)...")

        for batch_idx, batch_data in enumerate(train_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            ego = to_device_fn(batch_data)["ego"]
            out = self.model(ego)
            ld = ego["label_dict"]

            psm = out["psm"]                                  # [1, A, H, W]
            rm = out["rm"]                                    # [1, 7A, H, W]
            B, A, H, W = psm.shape
            pos = ld["pos_equal_one"].reshape(B, H, W, A).permute(0, 3, 1, 2) > 0
            neg = ld["neg_equal_one"].reshape(B, H, W, A).permute(0, 3, 1, 2) > 0
            cls_mask = (pos | neg).float()
            pos_o = pos.repeat_interleave(7, dim=1)           # [1, 7A, H, W]

            # Variance of the box values: predicted per anchor (variance-network
            # models) or the same noise_var for every anchor (other models).
            if "rm_logvar" in out:
                heteroscedastic = True
                var = torch.exp(
                    out["rm_logvar"].detach().clamp(logvar_min, logvar_max))
            else:
                heteroscedastic = False
                var = noise_var.repeat(A).view(1, -1, 1, 1).expand_as(rm)

            prob = torch.sigmoid(psm.detach())
            rm_pos = rm[pos_o]            # regression outputs on positives (keeps graph)
            std_pos = var[pos_o].sqrt()

            # For each fake label: draw it, compute its loss, square the gradient.
            for t in range(n_samples):
                y_cls = torch.bernoulli(prob, generator=gen)
                y_reg = rm_pos.detach() + std_pos * torch.randn(
                    rm_pos.shape, device=self.device, generator=gen)
                nll = (torch.nn.functional.binary_cross_entropy_with_logits(
                           psm, y_cls, reduction="none") * cls_mask).sum()
                nll = nll + ((rm_pos - y_reg).pow(2)
                             / (2.0 * std_pos.pow(2))).sum()
                grads = torch.autograd.grad(
                    nll, [params[n] for n in self.param_names],
                    retain_graph=t < n_samples - 1, allow_unused=True)
                for n, g in zip(self.param_names, grads):
                    if g is not None:
                        fisher[n] += g.detach().double().pow(2) / n_samples

            with torch.no_grad():
                rm_flat = rm.detach().permute(0, 2, 3, 1).reshape(-1, 7)
                tgt = ld["targets"].reshape(-1, 7)
                pmask = ld["pos_equal_one"].reshape(-1) > 0
                if pmask.any():
                    r = rm_flat[pmask] - tgt[pmask]
                    r[:, 6] = torch.sin(r[:, 6])
                    r = r[torch.isfinite(r).all(dim=1)]
                    resid_sq_sum += r.double().pow(2).sum(dim=0)
                    resid_count += r.shape[0]

            n_batches += 1
            if n_batches % 500 == 0:
                print(f"[Laplace] sampled-Fisher batch={n_batches}")

        if n_batches == 0:
            raise RuntimeError("No batches were processed.")

        # The saved noise_var (used at test time) comes from all frames of this
        # loop; the quick estimate above was only used for the fake labels.
        self.noise_var = (resid_sq_sum / max(resid_count, 1)).float()
        self.n_data = int(n_data) if n_data is not None else n_batches
        scale = self.n_data / n_batches
        self.fisher_diag = {n: (f * scale).float() for n, f in fisher.items()}
        self.curvature_type = f"sampled_fisher(T={n_samples})"

        print(
            f"\n[Laplace] Sampled Fisher summed over {n_batches} frames "
            f"(scaled to n_data={self.n_data}); regression noise: "
            f"{'predicted exp(rm_logvar)' if heteroscedastic else 'homoscedastic'}"
        )
        print("[Laplace] Observation noise variance [x,y,z,h,w,l,sin(yaw)]:",
              [round(v, 6) for v in self.noise_var.tolist()])
        self.print_fisher_statistics()

    # ---------------------------------------------------------

    def print_fisher_statistics(self):
        """Print min / median / mean / max of F for each weight tensor
        (quick check that F is not all zeros)."""

        print("\n========== Fisher statistics ==========")

        for name, f in self.fisher_diag.items():

            x = f.detach().flatten()

            print(f"\n{name}")
            print(f" min    : {x.min().item():.6e}")
            print(f" median : {x.median().item():.6e}")
            print(f" mean   : {x.mean().item():.6e}")
            print(f" max    : {x.max().item():.6e}")

        print("=======================================\n")

    # ---------------------------------------------------------
    # Choose the prior precision P0 from the training data
    # ---------------------------------------------------------

    def module_groups(self):
        """Weight names grouped by their module,
        e.g. 'reg_head' -> [reg_head.weight, reg_head.bias]."""
        groups = {}
        for name in self.param_names:
            groups.setdefault(name.rsplit(".", 1)[0], []).append(name)
        return groups

    @torch.no_grad()
    def optimize_prior_precision(self, alpha=1.0, grid=None, per_module=True):
        """
        Choose the prior precision P0 so that the "marginal likelihood" (how well
        the model explains the training data) is highest.

        per_module=True (default): one P0 for each module (layer). This is needed
        when the scope has modules of very different size, e.g. a layer with 1.5M
        weights and a head with 4k weights. Each module is solved on its own.
        Returns {module name: P0}.
        per_module=False: one P0 for all selected weights. Returns a number.
        """
        if per_module:
            result = {}
            for module, names in self.module_groups().items():
                result[module] = self._optimize_prior_group(names, alpha, grid)
            for module, p0 in result.items():
                print(f"[Laplace] Marginal-likelihood prior precision "
                      f"{module}: {p0:.4e} (alpha={alpha})")
            return result
        best = self._optimize_prior_group(self.param_names, alpha, grid)
        print(f"[Laplace] Marginal-likelihood prior precision: {best:.4e} "
              f"(alpha={alpha})")
        return best

    @torch.no_grad()
    def _optimize_prior_group(self, names, alpha=1.0, grid=None):
        """
        Find the best single P0 for the given weights.

        The part of the log marginal likelihood that depends on P0 is

            -0.5 * (P0 / alpha) * sum(theta_MAP^2)
            +0.5 * sum_i log( P0 / (F_i + P0) )

        We try 561 values of P0 between 1e-6 and 1e8 (log spaced) and keep the
        best one. This is fast because the formula is a simple sum.
        Only training data (through F) is used, never test data.

        Parameters
        ----------
        names : list of str
            Weights that share this P0.
        alpha : float
            Same alpha as later given to set_posterior.
        grid : torch.Tensor, optional
            Values of P0 to try.

        Returns
        -------
        float
            The best P0.
        """
        F = torch.cat([
            self.fisher_diag[name].reshape(-1).double()
            for name in names
        ])
        theta_sq = sum(
            self.theta_map[name].double().pow(2).sum()
            for name in names
        )

        if grid is None:
            grid = torch.logspace(-6, 8, 561, dtype=torch.float64)
        grid = grid.to(F.device)

        logml = torch.stack([
            -0.5 * (p0 / alpha) * theta_sq
            + 0.5 * torch.log(p0 / (F + p0)).sum()
            for p0 in grid
        ])
        return float(grid[int(torch.argmax(logml))])

    # ---------------------------------------------------------
    # Posterior
    # ---------------------------------------------------------

    def set_posterior(
        self,
        alpha=0.01,
        prior_precision=1.0
    ):
        """
        Build the posterior: std of every selected weight, using laplace-torch.

        laplace-torch cannot compute F for our detection loss, so F comes from
        fit_ggn_diag or fit_sampled_fisher_diag. We give F to laplace-torch,
        and laplace-torch computes the std and draws weight samples.

        We want  variance = alpha / (F + prior_precision).
        laplace-torch computes 1 / (H + P0), so we pass H = F / alpha and
        P0 = prior_precision / alpha.

        Parameters
        ----------
        alpha : float
            Scale of all variances. 0 means no uncertainty (sigma = 0).
        prior_precision : float or dict
            One P0, or {module name: P0} from optimize_prior_precision.

        Result
        ------
        Sets self.alpha, self.prior_precision, self.sigma and the laplace-torch
        object used by sample_weights().
        """
        if alpha < 0:
            raise ValueError("alpha must be >= 0.")
        p0_values = (list(prior_precision.values())
                     if isinstance(prior_precision, dict)
                     else [prior_precision])
        if min(p0_values) <= 0:
            raise ValueError("prior_precision must be > 0.")
        if TorchLaplace is None:
            raise ImportError(
                "laplace-torch is required. "
                "Install it with `pip install laplace-torch`."
            )

        self.alpha = float(alpha)
        if isinstance(prior_precision, dict):
            # One P0 per module -> one P0 value per weight
            owner = {n: m for m, ns in self.module_groups().items() for n in ns}
            missing = set(owner.values()) - set(prior_precision)
            if missing:
                raise ValueError(f"prior_precision has no value for {missing}")
            self.prior_precision = {m: float(v)
                                    for m, v in prior_precision.items()}
            prior_vec = torch.cat([
                torch.full((self.theta_map[n].numel(),),
                           self.prior_precision[owner[n]],
                           device=self.device)
                for n in self.param_names
            ])
        else:
            self.prior_precision = float(prior_precision)
            prior_vec = self.prior_precision

        # alpha = 0: no uncertainty, the model keeps its trained weights.
        if self.alpha == 0:
            self._torch_laplace = None
            self.sigma = {
                name: torch.zeros_like(v)
                for name, v in self.theta_map.items()
            }
            print(
                "\n[Laplace] alpha=0: "
                "deterministic MAP posterior baseline."
            )
            return

        # Only the selected weights have requires_grad=True (see __init__), so
        # laplace-torch uses exactly these weights.
        la = TorchLaplace(
            self.model,
            likelihood="regression",
            subset_of_weights="all",
            hessian_structure="diag",
            prior_precision=prior_vec / self.alpha,
        )

        fisher_vec = torch.cat([
            self.fisher_diag[name].reshape(-1)
            for name in self.param_names
        ]).to(self.device)

        theta_vec = torch.cat([
            self.theta_map[name].reshape(-1)
            for name in self.param_names
        ]).to(self.device)

        if fisher_vec.numel() != la.n_params:
            raise RuntimeError(
                f"Curvature has {fisher_vec.numel()} entries "
                f"but laplace-torch selected "
                f"{la.n_params} parameters."
            )

        # Give our own curvature to laplace-torch. We cannot use la.fit(loader),
        # because laplace-torch does not know OpenCOOD batches or our detection
        # loss. The posterior math after this is done by laplace-torch.
        la.H = fisher_vec / self.alpha
        la.mean = theta_vec
        la.n_data = 1
        la.n_outputs = 1
        la.loss = torch.zeros((), device=self.device)

        self._torch_laplace = la

        # posterior_scale = 1 / sqrt(H + P0) = sqrt(alpha / (F + P0)).
        # Cut the long vector back into one tensor per weight
        # (in the order of self.param_names).
        posterior_std_vec = la.posterior_scale.detach()

        self.sigma = {}
        offset = 0

        for name in self.param_names:
            ref = self.theta_map[name]
            n = ref.numel()

            self.sigma[name] = (
                posterior_std_vec[
                    offset:offset + n
                ]
                .view_as(ref)
                .clone()
            )

            offset += n

        print(
            "\n[Laplace] Posterior constructed "
            "with laplace-torch:"
        )
        print(" alpha           =", alpha)
        print(" prior precision =", prior_precision)

        self.print_sigma_statistics()

    # ---------------------------------------------------------

    def print_sigma_statistics(self):
        """Print, for each weight tensor, the spread of the trained weights next
        to the posterior std, to compare the noise size with the weight size."""

        print(
            "\n========== Posterior std statistics =========="
        )

        for name, sigma in self.sigma.items():

            x = sigma.detach().flatten()
            theta = self.theta_map[name].detach().flatten()

            print(f"\n{name}")

            print(
                f" parameter std : "
                f"{theta.std().item():.6e}"
            )

            print(
                f" sigma median  : "
                f"{x.median().item():.6e}"
            )

            print(
                f" sigma mean    : "
                f"{x.mean().item():.6e}"
            )

            print(
                f" sigma max     : "
                f"{x.max().item():.6e}"
            )

        print(
            "==============================================\n"
        )

    # ---------------------------------------------------------
    # Weight sampling
    # ---------------------------------------------------------

    @torch.no_grad()
    def sample_weights(self):
        """
        Replace the selected model weights by ONE random sample
        theta ~ N(theta_MAP, sigma^2).

        The sample is one long vector. It is written into the weights that have
        requires_grad=True, which are exactly the selected weights. With alpha = 0
        the trained weights are used instead. Call restore_map_weights() after use.
        """

        if self.sigma is None:
            raise RuntimeError(
                "Call set_posterior() first."
            )

        if self.alpha == 0:
            self.restore_map_weights()
            return

        if self._torch_laplace is None:
            raise RuntimeError(
                "laplace-torch posterior is not initialized."
            )

        sample = self._torch_laplace.sample(
            n_samples=1
        )[0]

        selected_params = [
            p
            for p in self.model.parameters()
            if p.requires_grad
        ]

        vector_to_parameters(
            sample,
            selected_params
        )

    # ---------------------------------------------------------

    @torch.no_grad()
    def restore_map_weights(self):
        """Put the trained weights back into the model (undo sampling)."""

        for name, p in self.model.named_parameters():

            if name in self.theta_map:
                p.copy_(
                    self.theta_map[name]
                )

    # ---------------------------------------------------------
    # Run the detector with random weights
    # ---------------------------------------------------------

    @torch.no_grad()
    def predict_raw(
        self,
        ego_data,
        T=10
    ):
        """
        Run the detector T times, each time with new random weights, and
        summarise the T outputs for every anchor.

        Parameters
        ----------
        ego_data : dict
            The "ego" part of an OpenCOOD batch.
        T : int
            Number of runs.

        Returns
        -------
        dict, per anchor:
            mean_cls_prob       [B, A, H, W]   mean of sigmoid(psm) over the T runs
            var_cls_prob        [B, A, H, W]   variance of sigmoid(psm)
            predictive_entropy  entropy of the mean probability
            mutual_information  predictive entropy - mean entropy of each run
                                (the model / epistemic part)
            mean_reg_encoded    [B, 7A, H, W]  mean box values
            var_reg_encoded     [B, 7A, H, W]  variance of the box values (model
                                part only; the caller adds the noise part)
            cls_prob_samples    [T, B, A, H, W]
            reg_samples         [T, B, 7A, H, W]

        Note: the faster "glm" and "linearized" methods are in
        tools/inference_laplace.py, not here.
        """

        if T < 1:
            raise ValueError(
                "T must be >= 1."
            )

        if self.sigma is None:
            raise RuntimeError(
                "Posterior not constructed."
            )

        psm_samples = []
        rm_samples = []

        try:

            for _ in range(T):

                self.sample_weights()

                output = self.model(
                    ego_data
                )

                psm_samples.append(
                    output["psm"].detach()
                )

                rm_samples.append(
                    output["rm"].detach()
                )

        finally:

            # Always put the trained weights back, even after an error.
            self.restore_map_weights()

        psm_stack = torch.stack(
            psm_samples,
            dim=0
        )

        rm_stack = torch.stack(
            rm_samples,
            dim=0
        )

        # -----------------------------------------------
        # Classification
        # -----------------------------------------------

        cls_prob_samples = torch.sigmoid(
            psm_stack
        )

        mean_cls_prob = cls_prob_samples.mean(
            dim=0
        )

        var_cls_prob = cls_prob_samples.var(
            dim=0,
            unbiased=False
        )

        # -----------------------------------------------
        # Predictive entropy
        # -----------------------------------------------

        predictive_entropy = self.binary_entropy(
            mean_cls_prob
        )

        expected_entropy = self.binary_entropy(
            cls_prob_samples
        ).mean(dim=0)

        # Model (epistemic) part of the class uncertainty
        mutual_information = (
            predictive_entropy
            - expected_entropy
        ).clamp_min(0.0)

        # -----------------------------------------------
        # Box values: mean and variance over the T runs
        # -----------------------------------------------

        mean_reg_encoded = rm_stack.mean(
            dim=0
        )

        var_reg_encoded = rm_stack.var(
            dim=0,
            unbiased=False
        )

        return {
            "mean_cls_prob":
                mean_cls_prob,

            "var_cls_prob":
                var_cls_prob,

            "predictive_entropy":
                predictive_entropy,

            "mutual_information":
                mutual_information,

            "mean_reg_encoded":
                mean_reg_encoded,

            "var_reg_encoded":
                var_reg_encoded,

            "cls_prob_samples":
                cls_prob_samples,

            "reg_samples":
                rm_stack
        }

    # ---------------------------------------------------------

    @staticmethod
    def binary_entropy(
        prob,
        eps=1e-8
    ):
        """Entropy of a yes / no probability: -p log p - (1-p) log(1-p), in nats.
        p is kept away from 0 and 1 to avoid log(0)."""

        p = prob.clamp(
            min=eps,
            max=1.0 - eps
        )

        return -(
            p * torch.log(p)
            +
            (1.0 - p)
            * torch.log(1.0 - p)
        )

    # ---------------------------------------------------------
    # Turn the mean probability back into a logit
    # ---------------------------------------------------------

    @staticmethod
    def probability_to_logit(
        probability,
        eps=1e-6
    ):
        """
        Inverse of sigmoid: sigmoid(logit(p)) == p.
        OpenCOOD's post-processing expects logits, so this lets us reuse it.
        """

        p = probability.clamp(
            min=eps,
            max=1.0 - eps
        )

        return torch.log(
            p / (1.0 - p)
        )

    # ---------------------------------------------------------

    def make_opencood_output(
        self,
        result
    ):
        """
        Make a normal OpenCOOD output dict {"psm": logits, "rm": box values}.

        The mean class value is a probability, but OpenCOOD expects a logit,
        so it is turned back into a logit first.
        """

        bayes_psm = self.probability_to_logit(
            result["mean_cls_prob"]
        )

        return {
            "psm":
                bayes_psm,

            "rm":
                result["mean_reg_encoded"]
        }

    # ---------------------------------------------------------
    # Save/load
    # ---------------------------------------------------------

    def save(
        self,
        path
    ):
        """
        Save everything needed to rebuild the posterior later without the
        training data: trained weights, F, weight names, n_data, noise_var,
        curvature type, and (if set) alpha, prior precision and sigma.
        """

        torch.save(
            {
                "theta_map":
                    self.theta_map,

                "fisher_diag":
                    self.fisher_diag,

                "param_names":
                    self.param_names,

                "alpha":
                    self.alpha,

                "prior_precision":
                    self.prior_precision,

                "sigma":
                    self.sigma,

                "n_data":
                    self.n_data,

                "noise_var":
                    self.noise_var,

                "curvature_type":
                    getattr(self, "curvature_type", "unknown")
            },
            path
        )

        print(
            f"[Laplace] Saved to {path}"
        )

    # ---------------------------------------------------------

    def load(
        self,
        path
    ):
        """
        Load a file made by save() (by compute_laplace.py).

        The file must be for the same scope (same weight names), otherwise a
        ValueError is raised. All tensors are moved to self.device and the model
        gets its trained weights back. Call set_posterior() after loading.
        """

        checkpoint = torch.load(
            path,
            map_location=self.device
        )

        self.theta_map = checkpoint[
            "theta_map"
        ]

        self.fisher_diag = checkpoint[
            "fisher_diag"
        ]

        if list(checkpoint["param_names"]) != list(self.param_names):
            raise ValueError(
                "Curvature file was computed for a different parameter scope:\n"
                f"  file:      {len(checkpoint['param_names'])} tensors, e.g. "
                f"{checkpoint['param_names'][:3]}\n"
                f"  requested: {len(self.param_names)} tensors, e.g. "
                f"{self.param_names[:3]}\n"
                "Use the same --param_scope as in compute_laplace.py."
            )
        self.param_names = checkpoint[
            "param_names"
        ]

        self.alpha = checkpoint.get(
            "alpha",
            None
        )

        self.prior_precision = checkpoint.get(
            "prior_precision",
            None
        )

        self.sigma = checkpoint.get(
            "sigma",
            None
        )

        self.n_data = checkpoint.get("n_data", None)
        self.curvature_type = checkpoint.get("curvature_type", "unknown")
        self.noise_var = checkpoint.get("noise_var", None)
        if self.noise_var is not None:
            self.noise_var = self.noise_var.to(self.device)

        if self.n_data is None:
            print(
                "[Laplace] WARNING: curvature file has no n_data -> it was "
                "made by the old batch-averaged Fisher, which is far too "
                "small (posterior = prior). Recompute it with "
                "compute_laplace.py."
            )

        # Move the loaded tensors to the current device.
        self.theta_map = {
            k: v.to(self.device)
            for k, v in self.theta_map.items()
        }

        self.fisher_diag = {
            k: v.to(self.device)
            for k, v in self.fisher_diag.items()
        }

        if self.sigma is not None:

            self.sigma = {
                k: v.to(self.device)
                for k, v in self.sigma.items()
            }

        self._torch_laplace = None

        self.restore_map_weights()

        print(
            f"[Laplace] Loaded {path}"
        )