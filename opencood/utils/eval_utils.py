"""
Detection evaluation (AP, TP, FP), used by every test script of the thesis.

How it works (same as the original OpenCOOD / V2V4Real code):
1. For each frame, caluclate_tp_fp() takes the detections from highest to
   lowest score and matches each one to a ground-truth box by
   bird's-eye-view IoU. It stores one TP or FP flag per detection.
2. At the end, calculate_ap() turns all flags into a precision / recall
   curve and computes the area under it (VOC-2010 rule, voc_ap).
   Note: as in the original code, the flags are sorted by score inside
   each frame, but NOT again across frames. We keep this, so our numbers
   can be compared with V2V4Real / OpenCOOD.
3. eval_final_results() writes AP, TP and FP for IoU 0.3 / 0.5 / 0.7, and
   if given the regression ECE and NLL, to <save_path>/eval.yaml.

A detection is a TP if its best IoU with a not-yet-matched ground-truth box
is at least the threshold. Each ground-truth box can be matched only once.
All other detections are FPs. Detections are what is left after the score
threshold (0.2 in the thesis configs) and NMS.
"""
import os

import numpy as np
import torch

from opencood.utils import common_utils
from opencood.hypes_yaml import yaml_utils


def voc_ap(rec, prec):
    """
    VOC-2010 Average Precision: the area under the precision / recall curve,
    after making precision never go up when recall goes up.

    Parameters
    ----------
    rec, prec : list of float
        Recall and precision after each detection (changed in place).

    Returns
    -------
    ap, mrec, mpre : AP, and the padded recall / smoothed precision lists.
    """
    rec.insert(0, 0.0)
    rec.append(1.0)
    mrec = rec[:]

    prec.insert(0, 0.0)
    prec.append(0.0)
    mpre = prec[:]

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    i_list = []
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            i_list.append(i)

    ap = 0.0
    for i in i_list:
        ap += ((mrec[i] - mrec[i - 1]) * mpre[i])
    return ap, mrec, mpre


def caluclate_tp_fp(det_boxes, det_score, gt_boxes, result_stat, iou_thresh,
                    left_range=-float('inf'), right_range=float('inf')):
    """
    Count true positives and false positives in one frame.

    Parameters
    ----------
    det_boxes : torch.Tensor
        Detected boxes, shape (N, 8, 3) or (N, 4, 2).
    det_score : torch.Tensor
        Score of each detected box.
    gt_boxes : torch.Tensor
        Ground-truth boxes.
    result_stat : dict
        The counters (tp, fp and gt lists for each IoU threshold); updated here.
    iou_thresh : float
        IoU threshold for a TP.
    left_range, right_range : float
        Only boxes whose distance from the ego car is between these two
        values are counted (default: all).
    """
    # fp and tp flags of this frame
    fp = []
    tp = []

    if det_boxes is not None:
        # turn the boxes into numpy arrays
        det_boxes = common_utils.torch_tensor_to_numpy(det_boxes)
        det_score = common_utils.torch_tensor_to_numpy(det_score)
        gt_boxes = common_utils.torch_tensor_to_numpy(gt_boxes)

        det_polygon_list_origin = list(common_utils.convert_format(det_boxes))
        gt_polygon_list_origin = list(common_utils.convert_format(gt_boxes))
        det_polygon_list = []
        gt_polygon_list = []
        det_score_new = []
        # drop boxes outside the distance range
        for i in range(len(det_polygon_list_origin)):
            det_polygon = det_polygon_list_origin[i]
            distance = np.sqrt(det_polygon.centroid.x ** 2 +
                               det_polygon.centroid.y ** 2)
            if left_range < distance < right_range:
                det_polygon_list.append(det_polygon)
                det_score_new.append(det_score[i])

        for i in range(len(gt_polygon_list_origin)):
            gt_polygon = gt_polygon_list_origin[i]
            distance = np.sqrt(gt_polygon.centroid.x ** 2 +
                               gt_polygon.centroid.y ** 2)
            if left_range < distance < right_range:
                gt_polygon_list.append(gt_polygon)

        gt = len(gt_polygon_list)
        det_score_new = np.array(det_score_new)
        # sort the detections by score, highest first
        score_order_descend = np.argsort(-det_score_new)

        # match detections to ground-truth boxes
        for i in range(score_order_descend.shape[0]):
            det_polygon = det_polygon_list[score_order_descend[i]]
            ious = common_utils.compute_iou(det_polygon, gt_polygon_list)

            if len(gt_polygon_list) == 0 or np.max(ious) < iou_thresh:
                fp.append(1)
                tp.append(0)
                continue

            fp.append(0)
            tp.append(1)

            gt_index = np.argmax(ious)
            gt_polygon_list.pop(gt_index)
    else:
        gt = gt_boxes.shape[0]
    result_stat[iou_thresh]['fp'] += fp
    result_stat[iou_thresh]['tp'] += tp
    result_stat[iou_thresh]['gt'] += gt


def calculate_ap(result_stat, iou):
    """
    Compute AP (and the precision / recall curve) for one IoU threshold.

    Parameters
    ----------
    result_stat : dict
        The counters from caluclate_tp_fp.
    iou : float
        IoU threshold.

    Note: this changes the tp / fp lists in result_stat[iou] into running
    sums (in place). So count TP and FP BEFORE calling it (as
    eval_final_results does).

    Returns
    -------
    ap, mrec, mprec
    """
    iou_5 = result_stat[iou]

    fp = iou_5['fp']
    tp = iou_5['tp']
    assert len(fp) == len(tp)

    gt_total = iou_5['gt']

    cumsum = 0
    for idx, val in enumerate(fp):
        fp[idx] += cumsum
        cumsum += val

    cumsum = 0
    for idx, val in enumerate(tp):
        tp[idx] += cumsum
        cumsum += val

    rec = tp[:]
    for idx, val in enumerate(tp):
        rec[idx] = float(tp[idx]) / gt_total

    prec = tp[:]
    for idx, val in enumerate(tp):
        prec[idx] = float(tp[idx]) / (fp[idx] + tp[idx])

    ap, mrec, mprec = voc_ap(rec[:], prec[:])

    return ap, mrec, mprec


def eval_final_results(result_stat, save_path, uncertainty_metrics=None):
    """
    Report AP, TP and FP at IoU 0.3 / 0.5 / 0.7, and the uncertainty metrics
    (regression ECE, NLL) if given. Everything is saved to
    <save_path>/eval.yaml and printed.

    Parameters
    ----------
    result_stat : dict
        {0.3 | 0.5 | 0.7: {'tp': [...], 'fp': [...], 'gt': int}}, filled by
        caluclate_tp_fp over the whole test set.
    save_path : str
        Folder for eval.yaml.
    uncertainty_metrics : dict, optional
        {'regression_ece': float, 'nll': float} from
        RegressionCalibrationAccumulator.summary().

    Returns
    -------
    dict with ap_30/50/70, tp_30/50/70, fp_30/50/70 (+ regression_ece, nll).
    """
    dump_dict = {}
    for iou in (0.3, 0.5, 0.7):
        key = int(round(iou * 100))
        # count TP / FP first: calculate_ap changes the lists into running sums
        tp = int(sum(result_stat[iou]['tp']))
        fp = int(sum(result_stat[iou]['fp']))
        ap, _, _ = calculate_ap(result_stat, iou)
        dump_dict.update({'ap_%d' % key: float(ap),
                          'tp_%d' % key: tp,
                          'fp_%d' % key: fp})
    if uncertainty_metrics:
        dump_dict.update({k: float(v) for k, v in uncertainty_metrics.items()})
    yaml_utils.save_yaml(dump_dict, os.path.join(save_path, 'eval.yaml'))

    print('The Average Precision at IOU 0.3 is %.3f, '
          'The Average Precision at IOU 0.5 is %.3f, '
          'The Average Precision at IOU 0.7 is %.3f'
          % (dump_dict['ap_30'], dump_dict['ap_50'], dump_dict['ap_70']))
    for key in (30, 50, 70):
        print('IoU 0.%d: TP %d, FP %d' % (key // 10, dump_dict['tp_%d' % key],
                                          dump_dict['fp_%d' % key]))
    if uncertainty_metrics:
        print('Regression ECE %.4f, NLL %.4f'
              % (dump_dict['regression_ece'], dump_dict['nll']))
    return dump_dict
