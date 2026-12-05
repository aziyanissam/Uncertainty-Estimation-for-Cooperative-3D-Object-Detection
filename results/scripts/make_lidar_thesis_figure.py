"""
Thesis figure: one OPV2V frame, ego LiDAR alone vs all connected vehicles merged.

(a) only the ego vehicle's scan, (b) the scans of all CAVs in the ego LiDAR frame
(same transform as the OpenCOOD loader). Ground-truth boxes: union of all CAVs'
labels inside the detection range of our configs (+-140.8 x +-40 m). A box is
drawn solid if at least MIN_PTS points of the shown point cloud fall inside it,
dashed otherwise, so the figure shows how many vehicles each setting can see.

Usage
  python results/scripts/make_lidar_thesis_figure.py <scenario_dir> <frame> <out_prefix>
Writes <out_prefix>.pdf (vector, points rasterised) and <out_prefix>.png (300 dpi).
"""
import os
import sys

import numpy as np
import open3d as o3d
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from opencood.utils.transformation_utils import x1_to_x2  # noqa: E402

X_RANGE, Y_RANGE, MIN_PTS = 140.8, 40.0, 5
COLORS = ['#d1495b', '#00798c', '#30a14e', '#edae49', '#66489c']


def load_yaml(p):
    """Read one OPV2V label file."""
    with open(p) as f:
        return yaml.load(f, Loader=yaml.Loader)


def corners(extent):
    """8 corners of a box with half sizes extent (l, w, h), centred at 0 (OpenCOOD order)."""
    l, w, h = extent
    return np.array([[l, -w, -h], [l, w, -h], [-l, w, -h], [-l, -w, -h],
                     [l, -w, h], [l, w, h], [-l, w, h], [-l, -w, h]])


def points_in_box(pts, c):
    """Number of points inside a box given its 8 corners (BEV polygon + z range)."""
    zmin, zmax = c[:, 2].min(), c[:, 2].max()
    m = (pts[:, 2] >= zmin) & (pts[:, 2] <= zmax)
    lo, hi = c[:4, :2].min(0), c[:4, :2].max(0)
    m &= (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
    if not m.any():
        return 0
    return int(Path(c[:4, :2]).contains_points(pts[m, :2]).sum())


def in_range(points):
    """Mask of the points inside the detection range."""
    return (np.abs(points[:, 0]) <= X_RANGE) & (np.abs(points[:, 1]) <= Y_RANGE)


def main():
    scen, frame, out = sys.argv[1], sys.argv[2], sys.argv[3]
    cavs = sorted(d for d in os.listdir(scen) if os.path.isdir(os.path.join(scen, d)))
    ego_pose = load_yaml(os.path.join(scen, cavs[0], frame + '.yaml'))['lidar_pose']

    # all scans in the ego LiDAR frame, and the labels of all CAVs together
    clouds, cav_pos, vehicles = [], [], {}
    for cav in cavs:
        meta = load_yaml(os.path.join(scen, cav, frame + '.yaml'))
        xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(scen, cav, frame + '.pcd')).points)
        T = x1_to_x2(meta['lidar_pose'], ego_pose)
        clouds.append((T[:3, :3] @ xyz.T).T + T[:3, 3])
        cav_pos.append(T[:2, 3])
        for vid, v in meta['vehicles'].items():
            vehicles[str(vid)] = v

    # ground-truth boxes (corners in the ego frame) inside the detection range
    boxes = []
    for vid, v in vehicles.items():
        x, y, z = v['location']
        c = v['center']
        r, yaw, p = v['angle']
        T = x1_to_x2([x + c[0], y + c[1], z + c[2], r, yaw, p], ego_pose)
        bc = (T[:3, :3] @ corners(v['extent']).T).T + T[:3, 3]
        ctr = bc.mean(0)
        if abs(ctr[0]) <= X_RANGE and abs(ctr[1]) <= Y_RANGE:
            boxes.append((vid in cavs, bc))

    merged = np.concatenate(clouds)
    cav_of = np.concatenate([np.full(len(c), i) for i, c in enumerate(clouds)])

    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.1), sharex=True)
    panels = [('(a) Ego vehicle only', clouds[0], np.zeros(len(clouds[0]), int)),
              (f'(b) Cooperative: {len(cavs)} connected vehicles merged into the ego frame', merged, cav_of)]
    stats = []
    for ax, (title, P, idx) in zip(axes, panels):
        m = in_range(P)
        for i in np.unique(idx):
            s = m & (idx == i)
            ax.scatter(P[s, 0], P[s, 1], s=0.15, lw=0, c=COLORS[i % 5], rasterized=True)
        # solid box = enough points to be seen, dashed = not
        seen = 0
        for is_cav, bc in boxes:
            n = points_in_box(P, bc)
            ok = n >= MIN_PTS
            seen += ok
            poly = bc[[0, 1, 2, 3, 0], :2]
            ax.plot(poly[:, 0], poly[:, 1], color='black', lw=0.8 if ok else 0.6,
                    ls='-' if ok else (0, (2, 1.5)), alpha=1 if ok else 0.6)
            ax.plot(poly[:2, 0], poly[:2, 1], color='black', lw=1.4 if ok else 0.6, alpha=1 if ok else 0.6)  # front edge
        stats.append(seen)
        n_cav = 1 if P is clouds[0] else len(cavs)
        for i in range(n_cav):
            ax.plot(*cav_pos[i], marker='^' if i == 0 else 'o', ms=4.5, mec='white', mew=0.6,
                    color=COLORS[i % 5], zorder=5)
        ax.set_title(f'{title}  ({seen} of {len(boxes)} vehicles with $\\geq${MIN_PTS} points)',
                     loc='left', fontsize=8.5, pad=3)
        ax.set_xlim(-X_RANGE, X_RANGE)
        ax.set_ylim(-Y_RANGE, Y_RANGE)
        ax.set_aspect('equal')
        ax.set_ylabel('y [m]')
        ax.tick_params(length=2, width=0.6)
    axes[1].set_xlabel('x [m] (ego LiDAR frame)')
    handles = [Line2D([], [], marker='^', ls='', color=COLORS[0], ms=5, label='ego vehicle')]
    handles += [Line2D([], [], marker='o', ls='', color=COLORS[i], ms=5, label=f'CAV {i}')
                for i in range(1, len(cavs))]
    handles += [Line2D([], [], color='black', lw=0.8, label=f'GT box, $\\geq${MIN_PTS} points'),
                Line2D([], [], color='black', lw=0.6, ls=(0, (2, 1.5)), alpha=0.6, label=f'GT box, <{MIN_PTS} points')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=7,
               handletextpad=0.3, columnspacing=0.9, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6)
    fig.savefig(out + '.pdf', dpi=400)
    fig.savefig(out + '.png', dpi=300)
    print('boxes', len(boxes), 'seen ego / coop', stats,
          'points ego / coop', int(in_range(clouds[0]).sum()), int(in_range(merged).sum()),
          'CAV dist', [round(float(np.linalg.norm(p)), 1) for p in cav_pos])


if __name__ == '__main__':
    main()
