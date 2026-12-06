"""
Object uncertainty plots: how sure is each method about where one car is?

For a few detected cars we draw, seen from above, the probability that a
point belongs to the car. A sure method gives a sharp edge; an unsure
method gives a wide blurry edge. This is Fig. 3 of Yun & Liu, CoRL 2022
(based on Wang et al., IROS 2020).

Each detected box is treated as a random box: its mean is the predicted
box, and its variance is the variance of the 7 encoded box values
[x, y, z, h, w, l, yaw] from the method's own test code (the same code as
the evaluation; the variance of the anchor that made the box). We draw many
random boxes in metres:
    centre  + N(0, (d * std_x)^2), N(0, (d * std_y)^2)   d = anchor diagonal
    length  * exp(N(0, std_l^2)),  width * exp(N(0, std_w^2))
    yaw     + N(0, std_yaw^2)
P(point inside the car) = the share of random boxes that contain the point.
Lines of equal P are drawn together with the LiDAR points, the true box and
the predicted box.

Each method is given as a --method "key=value,..." string (repeat it):
    label=...           panel title
    type=vn|laplace     which test code to use
    model_dir=...       trained model folder (config set to V2V4Real test)
    laplace_dir=...     (laplace) folder with laplace_diag.pt
    scope=heads|full    (laplace) must be the same as in compute_laplace.py
    part=aleatoric|epistemic|total (vn: aleatoric; laplace: epistemic or total)
    num_samples=200     (laplace, full) number of JVP samples

The cars are chosen automatically for each frame from the --reference
method (closest well-placed, farthest, and worst-placed correct detection;
IoU >= 0.5), or given with --object FRAME:X:Y. Every method shows its own
detection closest to that place (within --match_radius m).

type=mc (MC-dropout, as in inference_mc.py) is also accepted, with
model_dir=..., noise_log=<infer.log of the MC evaluation>, passes=20.

--style paper draws the look of Yun & Liu, CoRL 2022, Fig. 1 (c)/(d): white
background, black LiDAR points, purple ground-truth box, no detection box,
and viridis contours of the OBJECTNESS probability
    P(point belongs to a detected car) = score * P(point inside the random box)
at levels 0.1 ... 0.8 in a long strip around the car. A sure, well-placed
detection gives a compact bright blob on the true box (Fig. 1 d); an unsure
one gives wide, faint, smeared contours (Fig. 1 c). Rows = methods,
columns = cars.
"""

import argparse
import csv
import json
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from metrics.uncertainty_matching_utils import bev_iou_matrix
from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils
from opencood.uncertainty_laplace.inference_laplace import (
    aleatoric_variance,
    build_bayesian_output,
    laplace_forward_glm,
    laplace_forward_linearized,
    move_to_device,
)
from opencood.uncertainty_laplace.diagonal_laplace import DiagonalLaplace

# Probability levels drawn as lines.
LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9]


def parse_args():
    """Read the command-line options (see the top of this file for --method)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--method", action="append", required=True,
                   help="key=value,... (see module docstring). Repeat.")
    p.add_argument("--frames", type=int, nargs="+", default=[])
    p.add_argument("--cases", default=None,
                   help="paper style: JSON from find_corner_cases.py; one column per case "
                        "(frames are taken from it)")
    p.add_argument("--title", default="",
                   help="paper style: text put before the figure title (e.g. the detector)")
    p.add_argument("--object", action="append", default=[],
                   help="FRAME:X:Y — use this object instead of automatic choice.")
    p.add_argument("--reference", type=int, default=0,
                   help="Index of the --method used to choose objects.")
    p.add_argument("--output_dir", default="results/object_uncertainty")
    p.add_argument("--window", type=float, default=12.0,
                   help="Side length (m) of the square shown around the object.")
    p.add_argument("--res", type=float, default=0.05, help="Grid resolution (m).")
    p.add_argument("--box_samples", type=int, default=2000)
    p.add_argument("--match_radius", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--style", choices=["default", "paper"], default="default",
                   help="paper = Yun & Liu CoRL 2022 Fig. 1 (c)/(d) look")
    p.add_argument("--strip", type=float, nargs=2, default=[20.0, 7.0],
                   help="paper style: length and width (m) of the strip around the car")
    p.add_argument("--max_objects", type=int, default=3,
                   help="paper style: number of cars (columns) per frame")
    return p.parse_args()


def parse_method(text):
    """Turn one --method "key=value,..." string into a dict, check that the
    needed keys are there and fill in defaults (laplace: scope=heads,
    num_samples=200)."""
    spec = dict(kv.split("=", 1) for kv in text.split(","))
    if spec.get("type") == "mc":
        spec.setdefault("part", "total")
        spec["passes"] = int(spec.get("passes", 20))
        if "noise_log" not in spec:
            raise ValueError(f"mc method needs noise_log=...: {text}")
    for key in ("label", "type", "model_dir", "part"):
        if key not in spec:
            raise ValueError(f"--method needs {key}=...: {text}")
    if spec["type"] == "laplace":
        spec.setdefault("scope", "heads")
        spec["num_samples"] = int(spec.get("num_samples", 200))
        if "laplace_dir" not in spec:
            raise ValueError(f"laplace method needs laplace_dir=...: {text}")
    return spec


def load_model(model_dir, device):
    """Load config.yaml and the trained weights from model_dir.
    Returns (hypes, model in eval mode)."""
    hypes = load_yaml(None, argparse.Namespace(model_dir=model_dir))
    model = train_utils.create_model(hypes).to(device)
    _, model = train_utils.load_saved_model(model_dir, model)
    return hypes, model.to(device).eval()


# ---------------------------------------------------------------------------
# Detections of each method, with a variance [N, 7] per box (encoded units)
# ---------------------------------------------------------------------------

def run_method(spec, frames, dataset, device, seed):
    """
    Run one method on the given frames, with the SAME code as its evaluation
    script, and return the detections with their variance.

    vn      : one forward pass, variance = exp(rm_logvar) within the limits.
    laplace : posterior with alpha=1 and automatic prior; "glm" for
              scope=heads, "linearized" (JVP) for scope=full;
              part=total adds the noise variance.

    Returns
    -------
    hypes, {frame: {"boxes" [N,8,3], "scores" [N], "var" [N,7] (encoded
                    variance per box), "gt" [M,8,3], "pcd" [P,4]}}
    """
    hypes, model = load_model(spec["model_dir"], device)
    loss_args = hypes.get("loss", {}).get("args", {})
    lv_min = loss_args.get("log_var_min", -7.0)
    lv_max = loss_args.get("log_var_max", 7.0)

    laplace = None
    if spec["type"] == "laplace":
        laplace = DiagonalLaplace(model, param_scope=spec["scope"], device=device)
        laplace.load(os.path.join(spec["laplace_dir"], "laplace_diag.pt"))
        laplace.set_posterior(alpha=1.0,
                              prior_precision=laplace.optimize_prior_precision())

    results = {}
    for frame in frames:
        batch = move_to_device(
            dataset.collate_batch_test([dataset[frame]]), device)
        ego = batch["ego"]

        if spec["type"] == "vn":
            if spec["part"] != "aleatoric":
                raise ValueError("vn methods only have part=aleatoric")
            with torch.no_grad():
                out = model(ego)
            if "rm_logvar" not in out:
                raise ValueError(f"{spec['label']}: model has no variance head")
            rm_var = torch.exp(out["rm_logvar"].clamp(lv_min, lv_max))
            output = {"psm": out["psm"], "rm": out["rm"], "rm_var": rm_var}
        else:
            generator = torch.Generator(device=device).manual_seed(seed + frame)
            if spec["scope"] == "heads":
                result = laplace_forward_glm(laplace, ego)
            else:
                result = laplace_forward_linearized(
                    laplace, ego, spec["num_samples"], generator)
            rm_var = result["regression"]["variance"]
            if spec["part"] == "total":
                aleatoric = aleatoric_variance(
                    result, laplace, rm_var.shape, lv_min, lv_max)
                rm_var = rm_var + aleatoric
            elif spec["part"] != "epistemic":
                raise ValueError("laplace methods: part=epistemic or total")
            output = dict(build_bayesian_output(result), rm_var=rm_var)

        with torch.no_grad():
            boxes, scores, var, gt = dataset.post_process_with_variance(
                batch, {"ego": output})
        pcd = ego["origin_lidar"][0]
        results[frame] = {
            "boxes": _np(boxes, (0, 8, 3)),
            "scores": _np(scores, (0,)),
            "var": _np(var, (0, 7)),
            "gt": _np(gt, (0, 8, 3)),
            "pcd": pcd.cpu().numpy() if torch.is_tensor(pcd) else np.asarray(pcd),
        }

    del laplace, model
    torch.cuda.empty_cache()
    return hypes, results


def _np(x, empty_shape):
    """Tensor -> numpy array; None -> an empty array of shape empty_shape."""
    if x is None:
        return np.zeros(empty_shape, dtype=np.float32)
    return x.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _bev_corners(box):
    """The 4 corners (seen from above) of an (8, 3) corner box, in order around the centre."""
    xy = box[:4, :2].astype(np.float64)
    c = xy.mean(axis=0)
    return xy[np.argsort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))], c


def footprint(box):
    """Box seen from above: centre, direction of the long side, length, width."""
    xy, c = _bev_corners(box)
    e1, e2 = xy[1] - xy[0], xy[3] - xy[0]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    length, width = np.linalg.norm(e1), np.linalg.norm(e2)
    return c, e1 / length, length, width


def polygon(box):
    """Closed outline (5 x 2 points) of an (8, 3) corner box, for plotting."""
    xy, _ = _bev_corners(box)
    return np.vstack([xy, xy[:1]])


def metric_sigmas(var7, anchor_args):
    """Encoded box variance -> std of the centre (m), of log size, and of yaw (rad)."""
    d = np.hypot(anchor_args["l"], anchor_args["w"])
    sd = np.sqrt(np.maximum(var7, 0.0))
    return {"x": d * sd[0], "y": d * sd[1], "w": sd[4], "l": sd[5], "yaw": sd[6]}


def objectness_map(box, sig, gx, gy, n_samples, rng, device):
    """P(point inside the car) on the grid (gx, gy), from random boxes."""
    c, u, length, width = footprint(box)
    pts = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1),
                       dtype=torch.float32, device=device)
    inside = torch.zeros(pts.shape[0], device=device)
    chunk = 250
    for start in range(0, n_samples, chunk):
        n = min(chunk, n_samples - start)
        e = torch.tensor(rng.standard_normal((n, 5)), dtype=torch.float32,
                         device=device)
        cx = c[0] + sig["x"] * e[:, 0]
        cy = c[1] + sig["y"] * e[:, 1]
        half_l = 0.5 * length * torch.exp(sig["l"] * e[:, 2])
        half_w = 0.5 * width * torch.exp(sig["w"] * e[:, 3])
        ang = float(np.arctan2(u[1], u[0])) + sig["yaw"] * e[:, 4]
        ca, sa = torch.cos(ang), torch.sin(ang)
        dx = pts[None, :, 0] - cx[:, None]
        dy = pts[None, :, 1] - cy[:, None]
        along = dx * ca[:, None] + dy * sa[:, None]
        across = -dx * sa[:, None] + dy * ca[:, None]
        inside += ((along.abs() <= half_l[:, None])
                   & (across.abs() <= half_w[:, None])).float().sum(0)
    return (inside / n_samples).cpu().numpy().reshape(gx.shape)


def sigma_columns(sig):
    """The per-box std values as CSV columns (centre in m, log size, yaw in deg)."""
    return {"sigma_x_m": round(sig["x"], 4), "sigma_y_m": round(sig["y"], 4),
            "sigma_logl": round(sig["l"], 4), "sigma_logw": round(sig["w"], 4),
            "sigma_yaw_deg": round(float(np.degrees(sig["yaw"])), 3)}


def write_csv(rows, path):
    """Write a list of dicts as a CSV file (nothing if the list is empty)."""
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[obj-unc] saved {path}")


# ---------------------------------------------------------------------------
# Choose which cars to show
# ---------------------------------------------------------------------------

def true_positives(det):
    """Match detections to true boxes like in AP (IoU >= 0.5): list of (pred_idx, gt_idx)."""
    if len(det["boxes"]) == 0 or len(det["gt"]) == 0:
        return []
    ious = bev_iou_matrix(det["boxes"], det["gt"])
    used, pairs = set(), []
    for i in np.argsort(-det["scores"]):
        free = [j for j in range(len(det["gt"])) if j not in used]
        if not free:
            break
        j = free[int(np.argmax(ious[i, free]))]
        if ious[i, j] >= 0.5:
            used.add(j)
            pairs.append((int(i), int(j)))
    return pairs


def choose_objects(det, others=(), radius=2.0):
    """Pick the closest well-placed, the farthest and the worst-placed correct
    detection of the reference method. Prefer cars that every other method
    also found (a detection within radius m), so no panel is empty."""
    rows = []
    for i, j in true_positives(det):
        c = footprint(det["boxes"][i])[0]
        g = footprint(det["gt"][j])[0]
        if np.linalg.norm(c) < 3.0:
            # skip the ego car itself (it is labelled by the other vehicle)
            continue
        rows.append((i, float(np.linalg.norm(c)), float(np.linalg.norm(c - g))))
    common = [r for r in rows
              if all(nearest(o["boxes"], footprint(det["boxes"][r[0]])[0],
                             radius) is not None for o in others)]
    rows = common or rows
    if not rows:
        return []
    near = [r for r in rows if r[1] < 25.0] or rows
    picks = [("near, accurate", min(near, key=lambda r: r[2])),
             ("far", max(rows, key=lambda r: r[1])),
             ("worst localised", max(rows, key=lambda r: r[2]))]
    chosen, seen = [], set()
    for name, (i, _, _) in picks:
        if i not in seen:
            seen.add(i)
            chosen.append((name, footprint(det["boxes"][i])[0]))
    return chosen


def nearest(boxes, xy, radius):
    """Index of the box whose centre is closest to xy, or None if no box is
    within radius metres."""
    if len(boxes) == 0:
        return None
    dist = [np.linalg.norm(footprint(b)[0] - xy) for b in boxes]
    k = int(np.argmin(dist))
    return k if dist[k] <= radius else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Load the test set, run every method, choose the cars and save one
    figure per car with one panel per method."""
    args = parse_args()
    if args.cases:
        args.case_list = json.load(open(args.cases))
        args.frames = sorted({int(c["frame"]) for c in args.case_list})
    if not args.frames:
        raise SystemExit("give --frames or --cases")
    specs = [parse_method(m) for m in args.method]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    hypes0 = load_yaml(None, argparse.Namespace(model_dir=specs[0]["model_dir"]))
    dataset = build_dataset(hypes0, visualize=True, train=False)
    anchor_args = hypes0["postprocess"]["anchor_args"]

    detections = []
    for spec in specs:
        print(f"[obj-unc] running {spec['label']} ...")
        if spec["type"] == "mc":
            # lazy import: the scene script imports this file
            from opencood.tools.visualize_scene_uncertainty import run_mc
            hypes, det = run_mc(spec, args.frames, dataset, device, args.seed)
        else:
            hypes, det = run_method(spec, args.frames, dataset, device, args.seed)
        a = hypes["postprocess"]["anchor_args"]
        if (a["l"], a["w"], a["h"]) != (anchor_args["l"], anchor_args["w"],
                                         anchor_args["h"]):
            raise ValueError(f"{spec['label']}: different anchor sizes")
        detections.append(det)
    # MC results carry no point cloud: take it from a method that has one
    for frame in args.frames:
        pcd = next((d[frame]["pcd"] for d in detections if "pcd" in d[frame]), None)
        for d in detections:
            d[frame].setdefault("pcd", pcd)

    manual = {}
    for text in args.object:
        f, x, y = text.split(":")
        manual.setdefault(int(f), []).append(
            ("manual", np.array([float(x), float(y)])))

    if args.style == "paper":
        paper_figure(args, specs, detections, manual, anchor_args, device)
        return

    half = args.window / 2
    offs = np.arange(-half, half + 1e-9, args.res)
    csv_rows = []

    for frame in args.frames:
        ref = detections[args.reference][frame]
        others = [det[frame] for det in detections]
        objects = manual.get(frame) or choose_objects(ref, others,
                                                      args.match_radius)
        if not objects:
            print(f"[obj-unc] frame {frame}: no true positive to show")
            continue

        nrow, ncol = len(objects), len(specs)
        fig, axs = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.4 * nrow),
                                squeeze=False, constrained_layout=True)
        mappable = None
        for r, (obj_name, xy) in enumerate(objects):
            gx, gy = np.meshgrid(xy[0] + offs, xy[1] + offs)
            dist_ego = float(np.linalg.norm(xy))
            for col, (spec, det) in enumerate(zip(specs, detections)):
                ax = axs[r, col]
                d = det[frame]
                pcd = d["pcd"]
                m = (np.abs(pcd[:, 0] - xy[0]) < half) & (np.abs(pcd[:, 1] - xy[1]) < half)
                ax.scatter(pcd[m, 0], pcd[m, 1], s=1.0, c="0.55", linewidths=0,
                           zorder=1)
                g = nearest(d["gt"], xy, args.match_radius + 2)
                if g is not None:
                    gp = polygon(d["gt"][g])
                    ax.plot(gp[:, 0], gp[:, 1], "--", color="black", lw=1.6,
                            zorder=4, label="Ground truth (real car)")
                k = nearest(d["boxes"], xy, args.match_radius)
                if k is None:
                    ax.text(0.5, 0.5, "no detection", transform=ax.transAxes,
                            ha="center", va="center")
                else:
                    sig = metric_sigmas(d["var"][k], anchor_args)
                    rng = np.random.default_rng(args.seed + 1000 * frame + r)
                    prob = objectness_map(d["boxes"][k], sig, gx, gy,
                                          args.box_samples, rng, device)
                    # light blue (unlikely) -> dark blue (surely the car). No green, so the
                    # black true boxes and red detected boxes stay easy to see.
                    mappable = ax.contourf(gx, gy, prob, levels=[0.02] + LEVELS + [1.0],
                                           colors=["#bfe3ff", "#8cc8f5", "#5aa7e6",
                                                   "#3182cc", "#1a5ca8", "#0b3175"],
                                           alpha=0.9, zorder=2)
                    bp = polygon(d["boxes"][k])
                    ax.plot(bp[:, 0], bp[:, 1], "-", color="#e00000", lw=1.4,
                            zorder=5, label="Detection")
                    err = (float(np.linalg.norm(footprint(d["boxes"][k])[0]
                                                - footprint(d["gt"][g])[0]))
                           if g is not None else float("nan"))
                    csv_rows.append({
                        "frame": frame, "object": obj_name,
                        "x": round(float(xy[0]), 2), "y": round(float(xy[1]), 2),
                        "distance_m": round(dist_ego, 1), "method": spec["label"],
                        "score": round(float(d["scores"][k]), 3),
                        "centre_error_m": round(err, 3),
                        **sigma_columns(sig),
                        "area_p_ge_0.1_m2": round(float((prob >= 0.1).sum() * args.res ** 2), 2),
                        "area_p_ge_0.9_m2": round(float((prob >= 0.9).sum() * args.res ** 2), 2),
                    })
                ax.set_xlim(xy[0] - half, xy[0] + half)
                ax.set_ylim(xy[1] - half, xy[1] + half)
                ax.set_aspect("equal")
                ax.tick_params(labelsize=7)
                if r == 0:
                    ax.set_title(spec["label"], fontsize=9)
                if col == 0:
                    simple_name = {"near, accurate": "Near car", "far": "Far car",
                                   "worst localised": "Worst-placed car"}.get(obj_name, obj_name)
                    ax.set_ylabel(f"{simple_name} ({dist_ego:.0f} m away)\ny (m)",
                                  fontsize=8)
                if r == nrow - 1:
                    ax.set_xlabel("x (m)", fontsize=8)
        axs[0, 0].legend(loc="upper left", fontsize=6, framealpha=0.9)
        if mappable is not None:
            cb = fig.colorbar(mappable, ax=axs, fraction=0.02, pad=0.01)
            cb.set_label("Probability that this spot belongs to the car")
        fig.suptitle(f"V2V4Real test frame {frame:05d}: where each method thinks the car could be\n"
                     f"(dark blue = sure it is the car; a wide light-blue area = unsure about the car's position and size)",
                     fontsize=11)
        out = os.path.join(args.output_dir, f"object_uncertainty_frame{frame:05d}.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"[obj-unc] saved {out}")

    write_csv(csv_rows, os.path.join(args.output_dir, "object_uncertainty_summary.csv"))


PAPER_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


CASE_NAMES = {"near, accurate": "near car", "far": "far car", "worst localised": "worst-placed car",
              "far_tp": "far car (correct)", "sparse_tp": "few LiDAR points (correct)",
              "poorly_placed": "badly placed detection", "confident_fp": "confident false positive",
              "missed": "missed car", "normal_near": "normal, near (10-20 m)",
              "normal_mid": "normal, middle (20-40 m)", "normal_far": "normal, far (40-60 m)", "single_cav": "single-car frame (other car > 70 m)"}


def paper_figure(args, specs, detections, manual, anchor_args, device):
    """Yun & Liu, CoRL 2022, Fig. 1 (c)/(d) style. Rows = methods, columns =
    objects (several frames possible with --cases); figures of at most
    --max_objects columns, plus a CSV with the numbers behind them."""
    cmap = plt.get_cmap("viridis")
    norm = mpl.colors.BoundaryNorm(PAPER_LEVELS + [1.0], cmap.N)
    L, W = args.strip
    hx, hy = L / 2, W / 2

    items = []   # (frame, name, xy)
    if getattr(args, "case_list", None):
        items = [(int(c["frame"]), c["case"], np.array([c["x"], c["y"]]))
                 for c in args.case_list]
    else:
        for frame in args.frames:
            ref = detections[args.reference][frame]
            objs = (manual.get(frame) or choose_objects(
                ref, [det[frame] for det in detections], args.match_radius))
            if not objs:
                print(f"[obj-unc] frame {frame}: no true positive to show")
            items += [(frame, n, xy) for n, xy in objs[: args.max_objects]]

    gx, gy = np.meshgrid(np.arange(-hx, hx + 1e-9, args.res),
                         np.arange(-hy, hy + 1e-9, args.res))
    csv_rows = []
    chunks = [items[i:i + args.max_objects] for i in range(0, len(items), args.max_objects)]
    for part, chunk in enumerate(chunks, 1):
        nrow, ncol = len(specs), len(chunk)
        fig, axs = plt.subplots(nrow, ncol, squeeze=False,
                                figsize=(0.3 * L * ncol + 1.4, nrow * (0.3 * W + 0.35) + 0.4))
        for c, (frame, obj_name, xy) in enumerate(chunk):
            # rotate the view so the car lies along +x: heading of the true car,
            # else of the reference detection
            ref = detections[args.reference][frame]
            g0 = nearest(ref["gt"], xy, args.match_radius + 2)
            k0 = nearest(ref["boxes"], xy, args.match_radius)
            u = (footprint(ref["gt"][g0])[1] if g0 is not None else
                 footprint(ref["boxes"][k0])[1] if k0 is not None else np.array([1.0, 0.0]))
            ca, sa = u[0], u[1]

            def local(p, xy=xy, ca=ca, sa=sa):
                """ego-frame x, y (..., >=2) -> car-aligned x, y around the object."""
                q = np.array(p, dtype=np.float64, copy=True)
                dx, dy = q[..., 0] - xy[0], q[..., 1] - xy[1]
                q[..., 0], q[..., 1] = dx * ca + dy * sa, -dx * sa + dy * ca
                return q
            dist_ego = float(np.linalg.norm(xy))
            for r, (spec, det) in enumerate(zip(specs, detections)):
                ax = axs[r, c]
                d = det[frame]
                pcd = local(d["pcd"][:, :2])
                m = (np.abs(pcd[:, 0]) < hx) & (np.abs(pcd[:, 1]) < hy)
                ax.scatter(pcd[m, 0], pcd[m, 1], s=0.6, c="black", linewidths=0, zorder=1)
                g = nearest(d["gt"], xy, args.match_radius + 2)
                k = nearest(d["boxes"], xy, args.match_radius)
                if k is None:
                    ax.text(0.5, 0.88, "no detection", transform=ax.transAxes,
                            ha="center", va="center", fontsize=8,
                            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
                else:
                    sig = metric_sigmas(d["var"][k], anchor_args)
                    rng = np.random.default_rng(args.seed + 1000 * frame + c)
                    inside = objectness_map(local(d["boxes"][k]), sig, gx, gy,
                                            args.box_samples, rng, device)
                    score = float(d["scores"][k])
                    prob = score * inside
                    if prob.max() >= PAPER_LEVELS[0]:
                        ax.contourf(gx, gy, prob, levels=PAPER_LEVELS + [1.0],
                                    cmap=cmap, norm=norm, alpha=0.55, zorder=2)
                        ax.contour(gx, gy, prob, levels=PAPER_LEVELS, cmap=cmap,
                                   norm=norm, linewidths=0.9, zorder=3)
                    err = (float(np.linalg.norm(footprint(d["boxes"][k])[0]
                                                - footprint(d["gt"][g])[0]))
                           if g is not None else float("nan"))
                    ax.text(0.01, 0.97, f"score {score:.2f}   "
                            f"$\\sigma_x$ {sig['x']:.2f} m  $\\sigma_y$ {sig['y']:.2f} m  "
                            f"$\\sigma_{{yaw}}$ {np.degrees(sig['yaw']):.1f}°",
                            transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
                    csv_rows.append({
                        "frame": frame, "object": obj_name,
                        "x": round(float(xy[0]), 2), "y": round(float(xy[1]), 2),
                        "distance_m": round(dist_ego, 1), "method": spec["label"],
                        "score": round(score, 3), "centre_error_m": round(err, 3),
                        **sigma_columns(sig),
                        "peak_objectness": round(float(prob.max()), 3),
                        "area_obj_ge_0.1_m2": round(float((prob >= 0.1).sum() * args.res ** 2), 2),
                    })
                if g is not None:
                    gp = polygon(local(d["gt"][g]))
                    ax.plot(gp[:, 0], gp[:, 1], "-", color="#7b1fa2", lw=1.6, zorder=5)
                ax.set_xlim(-hx, hx)
                ax.set_ylim(-hy, hy)
                ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(0.6)
                if c == 0:
                    ax.set_ylabel(spec["label"], fontsize=9)
                if r == 0:
                    ax.set_title(f"{CASE_NAMES.get(obj_name, obj_name)}\nframe {frame}, "
                                 f"{dist_ego:.0f} m from ego", fontsize=9)
        fig.subplots_adjust(left=0.07, right=0.92, top=0.9, bottom=0.02,
                            wspace=0.03, hspace=0.08)
        cax = fig.add_axes([0.935, 0.25, 0.01, 0.5])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                          ticks=PAPER_LEVELS)
        cb.set_label("objectness probability = score × P(inside box)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        fig.suptitle(f"{args.title}V2V4Real test: bird's-eye view of each method's predictive "
                     f"distribution (purple = ground truth; style of Yun & Liu 2022, Fig. 1 c/d)",
                     fontsize=10)
        tag = (f"cases_part{part}" if getattr(args, "case_list", None)
               else "frames_" + "_".join(f"{f:05d}" for f in sorted({i[0] for i in chunk})))
        for ext in ("png", "pdf"):
            out = os.path.join(args.output_dir, f"object_uncertainty_paper_{tag}.{ext}")
            fig.savefig(out, dpi=220)
        plt.close(fig)
        print(f"[obj-unc] saved {out[:-4]}.png/.pdf")
    write_csv(csv_rows, os.path.join(args.output_dir, "object_uncertainty_paper_summary.csv"))


if __name__ == "__main__":
    main()
