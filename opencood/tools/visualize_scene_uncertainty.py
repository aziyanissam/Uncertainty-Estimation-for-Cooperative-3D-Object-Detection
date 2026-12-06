"""
Scene uncertainty figure: one V2V4Real frame seen from above.

It shows the LiDAR points of both vehicles (one colour per vehicle), the
true boxes, and every detection coloured by how unsure the method is about
its centre: sigma_c = sqrt(sigma_x^2 + sigma_y^2) in metres. One panel per
method, all with the same colour scale, so the methods can be compared on
the same scene.

The variances come from the same code as the evaluation: VN and Laplace
through visualize_object_uncertainty.run_method, MC-dropout as in
inference_mc.py (T runs averaged before NMS, variance between runs plus the
noise variance written in the MC evaluation's infer.log).

--style heatmap uses the same colours as the object figure (Yun & Liu 2022,
Fig. 1 c/d): white background, black LiDAR points, purple ground truth, and a
viridis heatmap of the objectness probability score * P(point inside the
random box) of every detection (maximum over detections), levels 0.1 ... 0.8.
One figure per frame, one panel per method. With --cases (JSON from
find_corner_cases.py) the frames are taken from it and each corner-case
object is circled.

--style paper draws the V2V4Real-paper look (Fig. 10): black background,
white LiDAR points, green ground-truth boxes, red detections, and around each
detection a transparent red band whose width is k * sigma_c (--halo_k, default
2), so a wider red band = a more uncertain box centre. One row per method, one
column per frame.

Methods are given as --method "key=value,..." strings, as in
visualize_object_uncertainty.py, plus type=mc with:
    model_dir=...       MC model folder (config set to V2V4Real test)
    noise_log=...       infer.log of the MC evaluation (noise variance)
    passes=20           number of MC runs
"""

import argparse
import ast
import json
import os
import re

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as MplPolygon
from shapely.geometry import Polygon as ShapelyPolygon

from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.uncertainty_laplace.inference_laplace import move_to_device
from opencood.tools.inference_mc import enable_mc_dropout, probability_to_logit
from opencood.tools.visualize_object_uncertainty import (
    CASE_NAMES,
    PAPER_LEVELS,
    _np,
    footprint,
    load_model,
    metric_sigmas,
    objectness_map,
    polygon,
    run_method,
)

CAV_COLOURS = ["#c0504d", "#4f9a4a"]  # ego, other CAV (as in imgs/scene1.png)


def parse_args():
    """Read the command-line options (see the top of this file for --method)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--method", action="append", required=True)
    p.add_argument("--frames", type=int, nargs="+", default=[])
    p.add_argument("--cases", default=None,
                   help="JSON from find_corner_cases.py (frames + objects to circle)")
    p.add_argument("--res", type=float, default=0.15, help="heatmap grid (m)")
    p.add_argument("--box_samples", type=int, default=500)
    p.add_argument("--output_dir", default="results/scene_uncertainty")
    p.add_argument("--x_range", type=float, nargs=2, default=[-70.0, 70.0])
    p.add_argument("--y_range", type=float, nargs=2, default=[-38.4, 38.4])
    p.add_argument("--ncols", type=int, default=3)
    p.add_argument("--model_name", default="F-Cooper")
    p.add_argument("--dataset_name", default="V2V4Real test",
                   help="dataset name shown in the figure title")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--style", choices=["default", "paper", "heatmap"], default="default",
                   help="paper = black background, white points, green GT, red detections "
                        "with a red sigma band (as in the V2V4Real paper, Fig. 10)")
    p.add_argument("--halo_k", type=float, default=2.0,
                   help="paper style: width of the red band = halo_k * sigma_c (m)")
    return p.parse_args()


def parse_method(text):
    """Turn one --method "key=value,..." string into a dict with defaults
    (laplace: scope=heads, part=total, num_samples=200; vn: part=aleatoric;
    mc: passes=20, and noise_log is required)."""
    spec = dict(kv.split("=", 1) for kv in text.split(","))
    for key in ("label", "type", "model_dir"):
        if key not in spec:
            raise ValueError(f"--method needs {key}=...: {text}")
    if spec["type"] == "laplace":
        spec.setdefault("scope", "heads")
        spec.setdefault("part", "total")
        spec["num_samples"] = int(spec.get("num_samples", 200))
    elif spec["type"] == "vn":
        spec.setdefault("part", "aleatoric")
    elif spec["type"] == "mc":
        spec["passes"] = int(spec.get("passes", 20))
        if "noise_log" not in spec:
            raise ValueError(f"mc method needs noise_log=...: {text}")
    return spec


def mc_noise_var(log_path):
    """Read the noise variance that inference_mc.py printed in its log.

    It reads the line "[MC] Observation noise variance ...: [7 values]", so
    the figure uses exactly the same noise as the reported results."""
    with open(log_path) as f:
        for line in f:
            m = re.search(r"\[MC\] Observation noise variance.*?:\s*(\[.*\])",
                          line)
            if m:
                return torch.tensor(ast.literal_eval(m.group(1)))
    raise ValueError(f"no MC observation noise in {log_path}")


def run_mc(spec, frames, dataset, device, seed):
    """
    MC-dropout detections with a variance per box, the same way as
    inference_mc.py: T runs with mc_dropout on, mean probability and mean box
    per anchor, variance = variance between runs + noise variance, then one
    NMS on the mean. The random seed is seed + frame.
    """
    hypes, model = load_model(spec["model_dir"], device)
    enable_mc_dropout(model)
    noise = mc_noise_var(spec["noise_log"]).to(device)
    results = {}
    for frame in frames:
        torch.manual_seed(seed + frame)
        batch = move_to_device(
            dataset.collate_batch_test([dataset[frame]]), device)
        with torch.no_grad():
            outs = [model(batch["ego"]) for _ in range(spec["passes"])]
            prob = torch.sigmoid(torch.stack([o["psm"] for o in outs]))
            rm = torch.stack([o["rm"] for o in outs])
            var = rm.var(dim=0, unbiased=False) + noise.repeat(
                rm.shape[2] // 7).view(1, -1, 1, 1)
            mean_rm = rm.mean(dim=0)
            output = {"psm": probability_to_logit(prob.mean(dim=0)),
                      "rm": mean_rm, "rm_var": var.expand_as(mean_rm)}
            boxes, scores, var, gt = dataset.post_process_with_variance(
                batch, {"ego": output})
        results[frame] = {"boxes": _np(boxes, (0, 8, 3)),
                          "scores": _np(scores, (0,)),
                          "var": _np(var, (0, 7)),
                          "gt": _np(gt, (0, 8, 3))}
    del model
    torch.cuda.empty_cache()
    return hypes, results


def cav_points(dataset, frame):
    """LiDAR points of every vehicle in the ego frame (ego first), and the
    position of each vehicle in the ego frame."""
    base = dataset.retrieve_base_data(frame, cur_ego_pose_flag=True)
    items = sorted(base.items(), key=lambda kv: not kv[1]["ego"])
    pts, origins = [], []
    for _, cav in items:
        xyz = cav["lidar_np"][:, :3]
        T = np.asarray(cav["params"]["transformation_matrix"])
        pts.append(xyz @ T[:3, :3].T + T[:3, 3])
        origins.append(T[:3, 3])
    return pts, origins


def main():
    """Run every method on the chosen frames and save one figure per frame,
    one panel per method, all with the same colour scale."""
    args = parse_args()
    args.case_list = json.load(open(args.cases)) if args.cases else []
    if args.case_list:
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
        print(f"[scene-unc] running {spec['label']} ...")
        if spec["type"] == "mc":
            _, det = run_mc(spec, args.frames, dataset, device, args.seed)
        else:
            _, det = run_method(spec, args.frames, dataset, device, args.seed)
        # centre uncertainty of every box: sigma_c = sqrt(sigma_x^2 + sigma_y^2)
        for d in det.values():
            sigmas = [metric_sigmas(v, anchor_args) for v in d["var"]]
            d["sigma_c"] = np.array([np.hypot(s["x"], s["y"]) for s in sigmas])
        detections.append(det)

    if args.style == "paper":
        paper_figure(args, specs, detections, dataset)
        return
    if args.style == "heatmap":
        heatmap_figure(args, specs, detections, dataset, anchor_args, device)
        return

    (x0, x1), (y0, y1) = args.x_range, args.y_range
    for frame in args.frames:
        pts, origins = cav_points(dataset, frame)
        sig_all = np.concatenate([det[frame]["sigma_c"] for det in detections])
        sig_all = sig_all[sig_all > 0]
        norm = LogNorm(vmin=np.percentile(sig_all, 2),
                       vmax=np.percentile(sig_all, 98))
        cmap = plt.get_cmap("plasma")

        ncol = args.ncols
        nrow = int(np.ceil(len(specs) / ncol))
        aspect = (y1 - y0) / (x1 - x0)
        fig, axs = plt.subplots(nrow, ncol,
                                figsize=(6.0 * ncol, 6.0 * aspect * nrow + 1.2),
                                squeeze=False, constrained_layout=True)
        for ax in axs.ravel()[len(specs):]:
            ax.axis("off")

        for ax, spec, det in zip(axs.ravel(), specs, detections):
            d = det[frame]
            for k, p in enumerate(pts):
                m = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
                ax.scatter(p[m, 0], p[m, 1], s=0.15, c=CAV_COLOURS[k % 2],
                           linewidths=0, alpha=0.5, zorder=1,
                           label="LiDAR, ego car" if k == 0 else "LiDAR, other car")
            for k, o in enumerate(origins):
                ax.plot(o[0], o[1], "*", color=CAV_COLOURS[k % 2], ms=11,
                        mec="black", mew=0.6, zorder=6)
            for i, g in enumerate(d["gt"]):
                gp = polygon(g)
                ax.plot(gp[:, 0], gp[:, 1], "--", color="black", lw=0.9,
                        zorder=3, label="Ground truth" if i == 0 else None)
            order = np.argsort(d["sigma_c"])
            for i in order:
                bp = polygon(d["boxes"][i])
                ax.plot(bp[:, 0], bp[:, 1], "-", lw=1.8, zorder=4,
                        color=cmap(norm(max(d["sigma_c"][i], norm.vmin))))
            med = np.median(d["sigma_c"]) if len(d["sigma_c"]) else float("nan")
            ax.set_title(f"{spec['label']}   ({len(d['boxes'])} detections, "
                         f"median $\\sigma_c$ {med:.2f} m)", fontsize=10)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ax.set_xlabel("x (m)", fontsize=8)
            ax.set_ylabel("y (m)", fontsize=8)

        handles, labels = axs[0, 0].get_legend_handles_labels()
        leg = axs[0, 0].legend(handles, labels, loc="upper left", fontsize=7,
                               framealpha=0.9, markerscale=12)
        leg.set_zorder(10)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=axs.ravel().tolist(), orientation="horizontal",
                          fraction=0.03, pad=0.02, aspect=60)
        cb.set_label("Predicted box-centre uncertainty $\\sigma_c$ (m), "
                     "same scale in every panel", fontsize=9)
        fig.suptitle(f"{args.model_name} on V2V4Real test, frame {frame}: detections "
                     "coloured by uncertainty (dashed = ground truth, "
                     "stars = the two cars)", fontsize=12)
        out = os.path.join(args.output_dir, f"scene_uncertainty_frame{frame:05d}.png")
        fig.savefig(out, dpi=170)
        plt.close(fig)
        print(f"[scene-unc] saved {out}")


def paper_figure(args, specs, detections, dataset):
    """V2V4Real-paper style (Fig. 10): rows = methods, columns = frames.

    Black background, white LiDAR points of both cars, green ground truth, red
    detections. The transparent red band around a detection is the box outline
    grown by halo_k * sigma_c, so its width shows the centre uncertainty."""
    (x0, x1), (y0, y1) = args.x_range, args.y_range
    frames = args.frames
    pts = {f: cav_points(dataset, f)[0] for f in frames}
    aspect = (y1 - y0) / (x1 - x0)
    panel_w = 7.0
    fig, axs = plt.subplots(len(specs), len(frames),
                            figsize=(panel_w * len(frames) + 0.6,
                                     panel_w * aspect * len(specs) + 0.9),
                            squeeze=False)
    fig.patch.set_facecolor("white")
    for r, (spec, det) in enumerate(zip(specs, detections)):
        for c, frame in enumerate(frames):
            ax = axs[r, c]
            d = det[frame]
            ax.set_facecolor("black")
            for p in pts[frame]:
                m = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
                ax.scatter(p[m, 0], p[m, 1], s=0.08, c="white", linewidths=0,
                           alpha=0.75, zorder=3, rasterized=True)
            for g in d["gt"]:
                gp = polygon(g)
                ax.plot(gp[:, 0], gp[:, 1], "-", color="#00ff00", lw=0.9, zorder=3)
            for i, b in enumerate(d["boxes"]):
                bp = polygon(b)
                band = ShapelyPolygon(bp[:4]).buffer(args.halo_k * d["sigma_c"][i],
                                                     join_style=1)
                if band.geom_type == "Polygon":
                    ax.add_patch(MplPolygon(np.asarray(band.exterior.coords), closed=True,
                                            fc="red", ec="none", alpha=0.55, zorder=2))
                    # keep the box inside black, so only a ring of width k*sigma_c is red
                    ax.add_patch(MplPolygon(bp[:4], closed=True, fc="black", ec="none", zorder=2.5))
                ax.plot(bp[:, 0], bp[:, 1], "-", color="red", lw=0.9, zorder=4)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            med = np.median(d["sigma_c"]) if len(d["sigma_c"]) else float("nan")
            ax.text(0.99, 0.02, f"median $\\sigma_c$ = {med:.2f} m", color="white",
                    fontsize=8, ha="right", va="bottom", transform=ax.transAxes)
            if c == 0:
                ax.set_ylabel(spec["label"], fontsize=11)
            if r == 0:
                ax.set_title(f"Frame {frame}", fontsize=11)
    handles = [Line2D([], [], color="#00ff00", lw=1.5, label="Ground truth"),
               Line2D([], [], color="red", lw=1.5, label="Prediction"),
               Patch(fc="red", alpha=0.55,
                     label=f"Uncertainty ring: width {args.halo_k:g}$\\sigma_c$ around the box "
                           "(wider = less certain centre)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"{args.model_name} on {args.dataset_name}: detections with uncertainty", fontsize=13)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97), h_pad=0.4, w_pad=0.4)
    tag = "_".join(f"{f:05d}" for f in frames)
    out = os.path.join(args.output_dir, f"paper_style_uncertainty_frames{tag}")
    fig.savefig(out + ".png", dpi=250)
    fig.savefig(out + ".pdf", dpi=300)
    plt.close(fig)
    print(f"[scene-unc] saved {out}.png / .pdf")


def heatmap_figure(args, specs, detections, dataset, anchor_args, device):
    """Scene heatmap in the colours of the object figure: objectness =
    score * P(inside random box), maximum over all detections."""
    cmap = plt.get_cmap("viridis")
    norm = mpl.colors.BoundaryNorm(PAPER_LEVELS + [1.0], cmap.N)
    ncol = args.ncols
    nrow = int(np.ceil(len(specs) / ncol))
    for frame in args.frames:
        pts = cav_points(dataset, frame)[0]
        cases = [c for c in args.case_list if int(c["frame"]) == frame]
        # the view grows to include every corner case of the frame (+ 10 m)
        (x0, x1), (y0, y1) = args.x_range, args.y_range
        for cs in cases:
            x0, x1 = min(x0, cs["x"] - 10), max(x1, cs["x"] + 10)
            y0, y1 = min(y0, cs["y"] - 10), max(y1, cs["y"] + 10)
        xs = np.arange(x0, x1 + 1e-9, args.res)
        ys = np.arange(y0, y1 + 1e-9, args.res)
        GX, GY = np.meshgrid(xs, ys)
        aspect = (y1 - y0) / (x1 - x0)
        fig, axs = plt.subplots(nrow, ncol, squeeze=False,
                                figsize=(6.2 * ncol + 1.0, 6.2 * aspect * nrow + 1.0))
        for ax in axs.ravel()[len(specs):]:
            ax.axis("off")
        for n, (ax, spec, det) in enumerate(zip(axs.ravel(), specs, detections)):
            d = det[frame]
            heat = np.zeros_like(GX)
            rng = np.random.default_rng(args.seed + frame)
            for b, sc, v in zip(d["boxes"], d["scores"], d["var"]):
                sig = metric_sigmas(v, anchor_args)
                c, _, length, _ = footprint(b)
                pad = 0.5 * length + 4 * max(sig["x"], sig["y"]) + 1.0
                ix = (xs >= c[0] - pad) & (xs <= c[0] + pad)
                iy = (ys >= c[1] - pad) & (ys <= c[1] + pad)
                if not ix.any() or not iy.any():
                    continue
                sub = np.ix_(iy, ix)
                p = float(sc) * objectness_map(b, sig, GX[sub], GY[sub],
                                               args.box_samples, rng, device)
                heat[sub] = np.maximum(heat[sub], p)
            for p in pts:
                m = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
                ax.scatter(p[m, 0], p[m, 1], s=0.05, c="black", linewidths=0,
                           alpha=0.6, zorder=1, rasterized=True)
            if heat.max() >= PAPER_LEVELS[0]:
                ax.contourf(GX, GY, heat, levels=PAPER_LEVELS + [1.0], cmap=cmap,
                            norm=norm, alpha=0.85, zorder=2)
            for g in d["gt"]:
                gp = polygon(g)
                ax.plot(gp[:, 0], gp[:, 1], "-", color="#7b1fa2", lw=0.8, zorder=4)
            for cs in cases:
                ax.add_patch(plt.Circle((cs["x"], cs["y"]), 4.0, fill=False, ls="--",
                                        lw=1.2, ec="#ff6f00", zorder=5))
                if n == 0:
                    ax.annotate(CASE_NAMES.get(cs["case"], cs["case"]), (cs["x"], cs["y"] + 4.5),
                                color="#ff6f00", fontsize=7, ha="center", va="bottom", zorder=6)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{spec['label']}  ({len(d['boxes'])} detections)", fontsize=10)
        fig.subplots_adjust(left=0.01, right=0.92, top=0.92, bottom=0.01,
                            wspace=0.03, hspace=0.08)
        cax = fig.add_axes([0.935, 0.2, 0.01, 0.6])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                          ticks=PAPER_LEVELS)
        cb.set_label("objectness probability = score × P(inside box)", fontsize=9)
        fig.suptitle(f"{args.model_name} on {args.dataset_name}, frame {frame}: uncertainty heatmap "
                     f"(purple = ground truth" + (", orange circle = example object" if cases else "")
                     + ")", fontsize=12)
        out = os.path.join(args.output_dir, f"scene_heatmap_frame{frame:05d}")
        fig.savefig(out + ".png", dpi=200)
        fig.savefig(out + ".pdf", dpi=250)
        plt.close(fig)
        print(f"[scene-unc] saved {out}.png / .pdf")


if __name__ == "__main__":
    main()
