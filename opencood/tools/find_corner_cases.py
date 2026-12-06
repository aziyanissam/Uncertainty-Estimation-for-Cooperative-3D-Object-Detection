"""
Find corner-case objects on the V2V4Real test set for the uncertainty figures.

Runs one (baseline) model on every test frame, matches its detections to the
ground truth (bird's-eye IoU, as in the AP code) and picks one object per
corner-case type:

    far_tp        correct detection (IoU >= 0.5) farthest from the ego car
    sparse_tp     correct detection whose true car has the fewest LiDAR points
    poorly_placed detection that overlaps a true car only a little
                  (0.1 <= IoU < 0.5), highest score
    confident_fp  detection with no true car nearby (IoU < 0.1), highest score
    missed        true car with >= 30 LiDAR points that got no detection
                  (IoU < 0.1), closest to the ego car
    single_cav    correct detection in a frame where only the ego car's LiDAR
                  is used (other car > 70 m away), farthest

Output: a JSON list of {"case", "frame", "x", "y", ...} that
visualize_object_uncertainty.py (--cases) and visualize_scene_uncertainty.py
(frames) read, plus a CSV with every candidate for checking.
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import torch

from metrics.uncertainty_matching_utils import bev_iou_matrix
from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils
from opencood.uncertainty_laplace.inference_laplace import move_to_device
from opencood.tools.visualize_object_uncertainty import _np, footprint


# boxes closer than this to the ego origin are the ego car itself
EGO_RADIUS = 6.0


def points_in_box(pcd, box):
    """Number of LiDAR points (x, y, z) inside an (8, 3) corner box."""
    c, u, length, width = footprint(box)
    z0, z1 = box[:, 2].min(), box[:, 2].max()
    d = pcd[:, :2] - c
    along = d @ u
    across = d @ np.array([-u[1], u[0]])
    m = ((np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)
         & (pcd[:, 2] >= z0) & (pcd[:, 2] <= z1))
    return int(m.sum())


def main():
    """Run the model on the test set (or read --from_csv) and pick the objects."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--model_dir", required=True)
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--min_points_missed", type=int, default=30)
    p.add_argument("--normal", action="store_true",
                   help="pick typical (normal) examples instead of corner cases "
                        "(see pick_normal); use with --from_csv")
    p.add_argument("--from_csv", default=None,
                   help="re-pick from an earlier *_all.csv instead of running the model")
    args = p.parse_args()
    if args.from_csv:
        rows = []
        for r in csv.DictReader(open(args.from_csv)):
            r = {k: (int(v) if k in ("frame", "ncav", "gt_points") else
                     v if k == "kind" else float(v)) for k, v in r.items()}
            if r["dist"] >= EGO_RADIUS:
                rows.append(r)
        (pick_normal if args.normal else pick_and_save)(rows, args)
        return

    hypes = load_yaml(None, argparse.Namespace(model_dir=args.model_dir))
    dataset = build_dataset(hypes, visualize=True, train=False)
    model = train_utils.create_model(hypes).cuda()
    _, model = train_utils.load_saved_model(args.model_dir, model)
    model.eval()

    rows = []
    for frame in range(len(dataset)):
        batch = move_to_device(dataset.collate_batch_test([dataset[frame]]), "cuda")
        ego = batch["ego"]
        with torch.no_grad():
            boxes, scores, gt = dataset.post_process(batch, {"ego": model(ego)})
        boxes, scores, gt = _np(boxes, (0, 8, 3)), _np(scores, (0,)), _np(gt, (0, 8, 3))
        pcd = ego["origin_lidar"][0].cpu().numpy()
        ncav = int(ego["record_len"][0])
        iou = bev_iou_matrix(boxes, gt) if len(boxes) and len(gt) else np.zeros((len(boxes), len(gt)))
        best_gt = iou.max(1) if len(gt) else np.zeros(len(boxes))
        best_det = iou.max(0) if len(boxes) else np.zeros(len(gt))
        for i in range(len(boxes)):
            c = footprint(boxes[i])[0]
            if np.linalg.norm(c) < EGO_RADIUS:      # the other CAV seen from ego
                continue
            j = int(iou[i].argmax()) if len(gt) else -1
            rows.append({"kind": "det", "frame": frame, "x": float(c[0]), "y": float(c[1]),
                         "dist": float(np.linalg.norm(c)), "score": float(scores[i]),
                         "iou": float(best_gt[i]), "ncav": ncav,
                         "gt_points": points_in_box(pcd, gt[j]) if j >= 0 and best_gt[i] > 0 else -1})
        for j in range(len(gt)):
            c = footprint(gt[j])[0]
            if np.linalg.norm(c) < EGO_RADIUS:
                continue
            rows.append({"kind": "gt", "frame": frame, "x": float(c[0]), "y": float(c[1]),
                         "dist": float(np.linalg.norm(c)), "score": float("nan"),
                         "iou": float(best_det[j]), "ncav": ncav,
                         "gt_points": points_in_box(pcd, gt[j])})
        if frame % 200 == 0:
            print(f"[corner] {frame}/{len(dataset)}", flush=True)
    pick_and_save(rows, args)


def pick_normal(rows, args):
    """Typical examples, one per distance band (near 10-20 m, mid 20-40 m,
    far 40-60 m), each from a different "normal" frame: both cars' LiDAR used,
    >= 5 correct detections (IoU >= 0.5) and <= 2 false positives (IoU < 0.1).
    In each band the correct detection whose IoU and score are closest to the
    median of all correct detections, with >= 50 LiDAR points, is chosen."""
    det = [r for r in rows if r["kind"] == "det"]
    tp = [r for r in det if r["iou"] >= 0.5]
    n_tp, n_fp, ncav = defaultdict(int), defaultdict(int), {}
    for r in det:
        n_tp[r["frame"]] += r["iou"] >= 0.5
        n_fp[r["frame"]] += r["iou"] < 0.1
        ncav[r["frame"]] = r["ncav"]
    normal = {f for f in ncav if ncav[f] == 2 and n_tp[f] >= 5 and n_fp[f] <= 2}
    med_iou = float(np.median([r["iou"] for r in tp]))
    med_score = float(np.median([r["score"] for r in tp]))
    out, used = [], set()
    for name, lo, hi in (("normal_near", 10, 20), ("normal_mid", 20, 40), ("normal_far", 40, 60)):
        cand = [r for r in tp if r["frame"] in normal and r["frame"] not in used
                and lo <= r["dist"] < hi and r["gt_points"] >= 50]
        if not cand:
            continue
        r = min(cand, key=lambda r: abs(r["iou"] - med_iou) / 0.1 + abs(r["score"] - med_score) / 0.1)
        used.add(r["frame"])
        out.append(dict(case=name, n_tp=n_tp[r["frame"]], n_fp=n_fp[r["frame"]],
                        **{k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in r.items() if k != "kind"}))
    print(f"[normal] {len(normal)} normal frames; median TP IoU {med_iou:.3f}, score {med_score:.3f}")
    json.dump(out, open(args.out, "w"), indent=1)
    for r in out:
        print("[normal]", r)


def pick_and_save(rows, args):
    """Choose one object per corner-case type and write JSON + all-candidates CSV."""
    det = [r for r in rows if r["kind"] == "det"]
    gts = [r for r in rows if r["kind"] == "gt"]
    tp = [r for r in det if r["iou"] >= 0.5]
    picks = {
        "far_tp": max(tp, key=lambda r: r["dist"]),
        "sparse_tp": min([r for r in tp if r["gt_points"] > 0], key=lambda r: r["gt_points"]),
        "poorly_placed": max([r for r in det if 0.1 <= r["iou"] < 0.5], key=lambda r: r["score"]),
        "confident_fp": max([r for r in det if r["iou"] < 0.1], key=lambda r: r["score"]),
        "missed": min([r for r in gts if r["iou"] < 0.1 and r["gt_points"] >= args.min_points_missed],
                      key=lambda r: r["dist"]),
    }
    single = [r for r in tp if r["ncav"] == 1]
    if single:
        picks["single_cav"] = max(single, key=lambda r: r["dist"])
    out = [dict(case=k, **{kk: (round(v, 3) if isinstance(v, float) else v)
                           for kk, v in r.items() if kk != "kind"})
           for k, r in picks.items()]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    if not args.from_csv:
        with open(args.out.replace(".json", "_all.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in out:
        print("[corner]", r)


if __name__ == "__main__":
    main()
