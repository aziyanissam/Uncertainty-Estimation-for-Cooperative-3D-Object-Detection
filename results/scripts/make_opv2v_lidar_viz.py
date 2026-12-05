"""
Make a LiDAR point cloud visualization of one OPV2V frame.

All connected vehicles (CAVs) of the frame are put into the ego LiDAR frame,
the same way the OpenCOOD loader does it (lidar_pose from each CAV's yaml).
The ground-truth boxes are the union of all CAVs' 'vehicles' lists, as in
OpenCOOD, plus the CAVs themselves.

Outputs
  <out_dir>/opv2v_lidar_<scenario>_<frame>.png   bird's-eye view (static)
  <out_dir>/opv2v_lidar_<scenario>_<frame>.json  data for the interactive 3D page

Usage
  python results/scripts/make_opv2v_lidar_viz.py <scenario_dir> <frame> <out_dir> [max_points_per_cav]
"""
import base64
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import open3d as o3d
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from opencood.utils.transformation_utils import x1_to_x2  # noqa: E402


X_RANGE, Y_RANGE = 140.8, 40.0  # detection range of our configs
COLORS = ['#e4572e', '#2e86ab', '#3bb273', '#f2a541', '#8e6c8a']


def load_yaml(path):
    """Read one OPV2V label file."""
    with open(path) as f:
        return yaml.load(f, Loader=yaml.Loader)


def box_corners(extent):
    """8 corners of a box with half sizes extent (l, w, h), centred at 0 (OpenCOOD order)."""
    l, w, h = extent
    return np.array([[l, -w, -h], [l, w, -h], [-l, w, -h], [-l, -w, -h],
                     [l, -w, h], [l, w, h], [-l, w, h], [-l, -w, h]])


def main():
    scen, frame, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    max_pts = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
    rng = np.random.default_rng(0)
    cavs = sorted(d for d in os.listdir(scen) if os.path.isdir(os.path.join(scen, d)))
    ego = cavs[0]
    ego_pose = load_yaml(os.path.join(scen, ego, frame + '.yaml'))['lidar_pose']

    # every CAV's scan in the ego LiDAR frame (at most max_pts points each)
    pts_all, cav_idx, inten_all, cav_info, vehicles = [], [], [], [], {}
    for i, cav in enumerate(cavs):
        meta = load_yaml(os.path.join(scen, cav, frame + '.yaml'))
        pcd = o3d.io.read_point_cloud(os.path.join(scen, cav, frame + '.pcd'))
        xyz = np.asarray(pcd.points)
        inten = np.asarray(pcd.colors)[:, 0] if pcd.has_colors() else np.zeros(len(xyz))
        T = x1_to_x2(meta['lidar_pose'], ego_pose)
        xyz = (T[:3, :3] @ xyz.T).T + T[:3, 3]
        n_raw = len(xyz)
        if len(xyz) > max_pts:
            keep = rng.choice(len(xyz), max_pts, replace=False)
            xyz, inten = xyz[keep], inten[keep]
        pts_all.append(xyz)
        inten_all.append(inten)
        cav_idx.append(np.full(len(xyz), i))
        dist = float(np.linalg.norm(T[:2, 3]))
        cav_info.append({'id': cav, 'points': int(n_raw), 'shown': int(len(xyz)),
                         'pos': [float(T[0, 3]), float(T[1, 3])], 'dist': dist,
                         'speed': float(meta.get('ego_speed', 0.0))})
        for vid, v in meta['vehicles'].items():
            vehicles[str(vid)] = v
        # Keep a place for the CAV itself. Its box comes from the other CAVs'
        # labels; if no other CAV labels it, it stays None and is skipped.
        vehicles.setdefault(str(cav), None)

    # ground-truth boxes (corners in the ego frame) inside the detection range
    boxes = []
    for vid, v in vehicles.items():
        if v is None:
            continue
        x, y, z = v['location']
        c = v['center']
        roll, yaw, pitch = v['angle']
        obj_pose = [x + c[0], y + c[1], z + c[2], roll, yaw, pitch]
        T = x1_to_x2(obj_pose, ego_pose)
        corners = (T[:3, :3] @ box_corners(v['extent']).T).T + T[:3, 3]
        ctr = corners.mean(0)
        if abs(ctr[0]) > X_RANGE or abs(ctr[1]) > Y_RANGE:
            continue
        boxes.append({'id': vid, 'cav': vid in cavs,
                      'corners': np.round(corners, 2).tolist()})

    pts = np.concatenate(pts_all)
    inten = np.concatenate(inten_all)
    cav_idx = np.concatenate(cav_idx).astype(np.uint8)
    name = f'opv2v_lidar_{os.path.basename(scen.rstrip("/"))}_{frame}'
    os.makedirs(out_dir, exist_ok=True)

    # data for the 3D page: positions as int16 centimetres, CAV index and
    # intensity as uint8, all base64 encoded
    q = np.clip(np.round(pts * 100), -32767, 32767).astype('<i2')
    data = {
        'scenario': os.path.basename(scen.rstrip('/')), 'frame': frame, 'ego': ego,
        'n': int(len(pts)), 'cavs': cav_info, 'boxes': boxes,
        'xyz': base64.b64encode(q.tobytes()).decode(),
        'cav': base64.b64encode(cav_idx.tobytes()).decode(),
        'intensity': base64.b64encode(np.clip(inten * 255, 0, 255).astype(np.uint8).tobytes()).decode(),
    }
    with open(os.path.join(out_dir, name + '.json'), 'w') as f:
        json.dump(data, f)

    # static bird's-eye view PNG
    fig, ax = plt.subplots(figsize=(16, 6), dpi=150)
    for i, cav in enumerate(cavs):
        m = (cav_idx == i) & (np.abs(pts[:, 0]) < X_RANGE) & (np.abs(pts[:, 1]) < Y_RANGE)
        label = f'CAV {cav}' + (' (ego)' if i == 0 else '')
        ax.scatter(pts[m, 0], pts[m, 1], s=0.05, c=COLORS[i % 5], label=label,
                   rasterized=True)
    for b in boxes:
        c = np.array(b['corners'])[[0, 1, 2, 3, 0], :2]
        ax.plot(c[:, 0], c[:, 1], color='black' if b['cav'] else '#444', lw=1.4 if b['cav'] else 0.7)
    ax.set_xlim(-X_RANGE, X_RANGE)
    ax.set_ylim(-Y_RANGE, Y_RANGE)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m] (ego LiDAR frame)')
    ax.set_ylabel('y [m]')
    ax.set_title(f'OPV2V test {data["scenario"]}, frame {frame}: {len(cavs)} CAVs merged, '
                 f'{len(boxes)} GT vehicles in range')
    ax.legend(loc='upper right', markerscale=60, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name + '.png'))
    print(name, 'points', len(pts), 'boxes', len(boxes))
    for c in cav_info:
        print(c)


if __name__ == '__main__':
    main()
