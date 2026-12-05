import os
from collections import OrderedDict

import numpy as np
import torch

from opencood.utils.common_utils import torch_tensor_to_numpy


def inference_no_fusion(batch_data, model, dataset):
    """
    Model inference for late fusion.
    Parameters
    ----------
    batch_data : dict
    model : opencood.object
    dataset : opencood.LateFusionDataset
    Returns
    -------
    pred_box_tensor : torch.Tensor
        The tensor of prediction bounding box after NMS.
    gt_box_tensor : torch.Tensor
        The tensor of gt bounding box.
    """
    output_dict = OrderedDict()

    for cav_id, cav_content in batch_data.items():
        if cav_id == 'ego':
            output_dict[cav_id] = model(cav_content)

    pred_box_tensor, pred_score, gt_box_tensor = \
        dataset.post_process(batch_data,
                             output_dict)

    return pred_box_tensor, pred_score, gt_box_tensor


def inference_late_fusion(batch_data, model, dataset):
    """
    Model inference for late fusion.

    Parameters
    ----------
    batch_data : dict
    model : opencood.object
    dataset : opencood.LateFusionDataset

    Returns
    -------
    pred_box_tensor : torch.Tensor
        The tensor of prediction bounding box after NMS.
    gt_box_tensor : torch.Tensor
        The tensor of gt bounding box.
    """
    output_dict = OrderedDict()

    for cav_id, cav_content in batch_data.items():
        output_dict[cav_id] = model(cav_content)

    pred_box_tensor, pred_score, gt_box_tensor = \
        dataset.post_process(batch_data,
                             output_dict)

    return pred_box_tensor, pred_score, gt_box_tensor


def inference_early_fusion(batch_data, model, dataset):
    """
    Model inference for early fusion.

    Parameters
    ----------
    batch_data : dict
    model : opencood.object
    dataset : opencood.EarlyFusionDataset

    Returns
    -------
    pred_box_tensor : torch.Tensor
        The tensor of prediction bounding box after NMS.
    gt_box_tensor : torch.Tensor
        The tensor of gt bounding box.
    """
    output_dict = OrderedDict()
    cav_content = batch_data['ego']

    output_dict['ego'] = model(cav_content)

    pred_box_tensor, pred_score, gt_box_tensor = \
        dataset.post_process(batch_data,
                             output_dict)

    return pred_box_tensor, pred_score, gt_box_tensor


def inference_intermediate_fusion(batch_data, model, dataset):
    """
    Model inference for early fusion.

    Parameters
    ----------
    batch_data : dict
    model : opencood.object
    dataset : opencood.EarlyFusionDataset

    Returns
    -------
    pred_box_tensor : torch.Tensor
        The tensor of prediction bounding box after NMS.
    gt_box_tensor : torch.Tensor
        The tensor of gt bounding box.
    """
    return inference_early_fusion(batch_data, model, dataset)


def save_prediction_gt(pred_tensor, gt_tensor, pcd, timestamp, save_path):
    """
    Save the point cloud, ground truth and prediction of one frame as npy
    files. Frames without a prediction only get the point cloud and ground
    truth.
    """
    np.save(os.path.join(save_path, '%04d_pcd.npy' % timestamp),
            torch_tensor_to_numpy(pcd))
    np.save(os.path.join(save_path, '%04d_gt.npy' % timestamp),
            torch_tensor_to_numpy(gt_tensor))

    if pred_tensor is None:
        print(f"[Warning] No prediction at frame {timestamp}")
        return
    np.save(os.path.join(save_path, '%04d_pred.npy' % timestamp),
            torch_tensor_to_numpy(pred_tensor))


def save_prediction_gt_with_variance(pred_tensor, gt_tensor, pcd,
                                     timestamp, save_path,
                                     pred_var_tensor=None,
                                     pred_score=None):
    """
    Same as save_prediction_gt, plus the variance (%04d_var.npy, (N, 7)) and
    the score (%04d_score.npy, (N,)) of every predicted box, if given.
    """
    save_prediction_gt(pred_tensor, gt_tensor, pcd, timestamp, save_path)
    if pred_tensor is None:
        return
    if pred_var_tensor is not None:
        np.save(os.path.join(save_path, '%04d_var.npy' % timestamp),
                torch_tensor_to_numpy(pred_var_tensor))
    if pred_score is not None:
        np.save(os.path.join(save_path, '%04d_score.npy' % timestamp),
                torch_tensor_to_numpy(pred_score))
