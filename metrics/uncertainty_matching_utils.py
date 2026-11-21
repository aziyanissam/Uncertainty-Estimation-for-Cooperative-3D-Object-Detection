"""
Small box helpers used by the uncertainty plots:
- bev_iou_matrix: bird's-eye-view IoU between predicted and true boxes
- centre_variance_m2: variance of the box centre in m^2
"""

import numpy as np
import torch
from shapely.geometry import MultiPoint


def _to_numpy(x):
    """Tensor or list -> numpy array (None stays None)."""
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _bev_polygon(box):
    """Bird's-eye-view outline of one corner box [8, 3] (the x / y corners).
    None if the box has no area."""
    xy = np.asarray(box, dtype=np.float64)[:, :2]
    poly = MultiPoint(xy).convex_hull
    if poly.is_empty or poly.area <= 0.0:
        return None
    return poly


def bev_iou_matrix(pred_boxes, gt_boxes):
    """
    Bird's-eye-view IoU between every predicted and every true box.

    Parameters
    ----------
    pred_boxes : [N, 8, 3] corner boxes (tensor or array), or None
    gt_boxes   : [M, 8, 3] corner boxes, or None

    Returns
    -------
    np.ndarray [N, M]
        IoU of the box outlines seen from above (height is ignored).
        0 for boxes with no area.
    """
    pred_boxes = _to_numpy(pred_boxes)
    gt_boxes = _to_numpy(gt_boxes)
    n_pred = 0 if pred_boxes is None else len(pred_boxes)
    n_gt = 0 if gt_boxes is None else len(gt_boxes)
    out = np.zeros((n_pred, n_gt), dtype=np.float64)
    if n_pred == 0 or n_gt == 0:
        return out

    pred_polys = [_bev_polygon(b) for b in pred_boxes]
    gt_polys = [_bev_polygon(b) for b in gt_boxes]
    for i, p in enumerate(pred_polys):
        if p is None:
            continue
        for j, g in enumerate(gt_polys):
            if g is None:
                continue
            inter = p.intersection(g).area
            union = p.area + g.area - inter
            if union > 0.0:
                out[i, j] = inter / union
    return out


def centre_variance_m2(var, anchor_args, dim_axis=-1):
    """
    Variance of the box centre in m^2, from the encoded variance.

    Encoded order is [x, y, z, h, w, l, yaw]. In the encoding, x and y are
    divided by the anchor diagonal d = sqrt(l^2 + w^2), and z by the anchor
    height h (see VoxelPostprocessor.delta_to_boxes3d). So in metres:
        centre variance = d^2 * (var_x + var_y) + h^2 * var_z
    = the expected squared 3-D error of the centre.
    Works for torch tensors and numpy arrays; dim_axis is the axis of the
    7 values.
    """
    d2 = float(anchor_args['l']) ** 2 + float(anchor_args['w']) ** 2
    h2 = float(anchor_args['h']) ** 2
    if torch.is_tensor(var):
        comp = lambda k: var.select(dim_axis, k)
    else:
        comp = lambda k: np.take(var, k, axis=dim_axis)
    return d2 * (comp(0) + comp(1)) + h2 * comp(2)
