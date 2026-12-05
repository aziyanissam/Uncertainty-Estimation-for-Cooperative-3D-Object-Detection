"""
Evaluate the OpenCOOD detector using post-fusion MC Dropout.

MC Dropout inference steps:
---------------------------
1. Load the trained model checkpoint.

2. Set the model to evaluation mode and enable only the
   dedicated MC Dropout layer.

3. Perform feature extraction and cooperative fusion once
   for each test scene.

4. Store the fused features and reuse them for T forward passes.
   Only dropout and the classification and regression heads
   are executed multiple times.

5. Calculate the mean and variance of the predictions:
   - Classification mean: final object probability.
   - Classification variance: classification uncertainty.
   - Regression mean: final encoded bounding box prediction.
   - Regression variance: bounding box uncertainty.

6. Calculate the regression uncertainty based on the selected mode:
   - Epistemic: variance of the MC predictions.
   - Total: epistemic variance + estimated observation noise.

   Observation noise is estimated using the mean squared error
   (MSE) between predictions and ground truth on training data.
   This is an approximation of observation noise and may also
   include model errors.

7. Perform NMS once using the mean predictions to remove
   duplicate bounding boxes.

8. Evaluate detection performance and uncertainty using
   AP, ECE and NLL.

9. Save the evaluation results in eval.yaml and the predictions
   and uncertainty maps in visualization_npz_mc/.

Usage:
------
python opencood/tools/inference_mc.py \
    --model_dir <checkpoint_dir> \
    --fusion_method intermediate \
    --mc_passes 20

T is the number of MC passes (20 by default).

This approach avoids repeating feature extraction and cooperative
fusion during every MC pass. It reduces unnecessary computations
while preserving the MC Dropout uncertainty estimation method.

The existing trained checkpoint can be reused without retraining,
provided the computation before dropout is deterministic.
"""
import argparse
import copy
import os
import time

import torch
import torch.nn as nn
import open3d as o3d
from torch.utils.data import DataLoader
import cv2
import numpy as np


import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils, infrence_utils, extra_gt
from opencood.data_utils.datasets import build_dataset
from opencood.visualization import vis_utils
from opencood.utils import eval_utils
from metrics.calibration_utils import RegressionCalibrationAccumulator


def save_uncertainty_maps(var_psm, var_rm, save_dir, frame_id):
    """
    Debug helper (not used in the main loop): save the class and box variance
    maps of one frame as colour PNG images (mean over anchors, each scaled to
    its own maximum).
    """

    os.makedirs(save_dir, exist_ok=True)

    psm_map = var_psm.mean(dim=1).squeeze().detach().cpu().numpy()
    psm_max = psm_map.max()
    if psm_max > 0:
        psm_map = psm_map / psm_max
    psm_map = np.uint8(psm_map * 255)
    psm_color = cv2.applyColorMap(psm_map, cv2.COLORMAP_JET)
    psm_color = cv2.resize(psm_color, (800, 400))

    rm_map = var_rm.mean(dim=1).squeeze().detach().cpu().numpy()
    rm_max = rm_map.max()
    if rm_max > 0:
        rm_map = rm_map / rm_max
    rm_map = np.uint8(rm_map * 255)
    rm_color = cv2.applyColorMap(rm_map, cv2.COLORMAP_JET)
    rm_color = cv2.resize(rm_color, (800, 400))

    cv2.imwrite(
        os.path.join(save_dir, f"psm_uncertainty_{frame_id:05d}.png"),
        psm_color
    )
    cv2.imwrite(
        os.path.join(save_dir, f"rm_uncertainty_{frame_id:05d}.png"),
        rm_color
    )


def enable_mc_dropout(model):
    """
    Enable only the MC Dropout layer after cooperative fusion.
    Keep all other layers in evaluation mode.

    Check that the model contains the required feature extraction
    and prediction functions.

    These checks ensure that the correct layers are enabled,
    but do not guarantee that all operations before dropout
    produce identical results every time.
    """
    model.eval()
    for name in ('extract_fused_features', 'predict_from_features'):
        if not callable(getattr(model, name, None)):
            raise RuntimeError(f'Model must implement {name}() for feature reuse.')

    dropout = getattr(model, 'mc_dropout', None)
    if not isinstance(dropout, nn.Dropout) or dropout.inplace:
        raise RuntimeError('Expected a dedicated, non-inplace nn.Dropout layer.')
    if not 0 < dropout.p < 1:
        raise ValueError('MC dropout probability must be between 0 and 1.')

    # BatchNorm, backbone and fusion stay in evaluation mode.
    dropout.train()
    active = [name for name, module in model.named_modules() if module.training]
    if active != ['mc_dropout']:
        raise RuntimeError(f'Unexpected modules in training mode: {active}')
    print(f'[MC-Dropout] Enabled mc_dropout (p={dropout.p})')


@torch.no_grad()
def collect_mc_samples(model, data_dict, mc_passes):
    """
    Extract and store the fused features once for each scene.

    Run dropout and the detection heads T times using the same
    stored features, with a different random dropout mask each time.

    Returns
    -------
    psm_stack: Classification logits [T, B, A, H, W].
    rm_stack: Encoded bounding box predictions [T, B, 7*A, H, W].

        T: Number of MC passes
        B: Batch size
        A: Number of anchors per grid cell
        H: Feature map height
        W: Feature map width

    Dimension 0 contains the predictions from all MC passes
    and is used to calculate the mean and variance.
    """
    if mc_passes < 2:
        raise ValueError('Use at least two MC passes to estimate variance.')

    # Run the expensive feature encoder, backbone and fusion only once.
    fused_features = model.extract_fused_features(data_dict)
    psm_samples, rm_samples = [], []

    # Reuse the original features with a fresh dropout mask on every pass.
    # Do not reset the random seed here: that would repeat the masks.
    for _ in range(mc_passes):
        output = model.predict_from_features(fused_features)
        psm_samples.append(output['psm'].detach())
        rm_samples.append(output['rm'].detach())

    return torch.stack(psm_samples, dim=0), torch.stack(rm_samples, dim=0)


def probability_to_logit(probability, eps=1e-6):
    """
    Inverse of sigmoid: sigmoid(logit(p)) == p. OpenCOOD post-processing
    expects logits, so the mean probability is turned back into a logit
    (same as DiagonalLaplace.probability_to_logit).
    """
    p = probability.clamp(min=eps, max=1.0 - eps)
    return torch.log(p / (1.0 - p))


@torch.no_grad()
def estimate_noise_var(model, hypes, device, n_frames, train_dataset='opv2v'):
    """
    Estimate the observation noise for the seven bounding box
    parameters [x, y, z, h, w, l, sin(dyaw)].

    Dropout is disabled, and the model makes predictions on
    n_frames training scenes.

    The predicted bounding box values are compared with the
    ground truth values of positive anchors. The mean squared
    error (MSE) is calculated for each box parameter.

    Total regression uncertainty is calculated by adding this
    estimated noise variance to the MC Dropout variance.

    This addition is based on Gal and Ghahramani (2016).
    However, using MSE to estimate observation noise is an
    approximation, not the exact method described in the paper.
    It may also include model prediction errors.

    For yaw, the sine of the prediction error is used to estimate
    noise, while MC Dropout uses the variance of the raw yaw values.
    This difference is kept from the original implementation
    and should be validated for consistency.
    """
    train_hypes = copy.deepcopy(hypes)
    train_hypes['dataset'] = train_dataset
    ds = build_dataset(train_hypes, visualize=False, train=True)
    loader = DataLoader(ds, batch_size=1, num_workers=4, shuffle=False,
                        collate_fn=ds.collate_batch_train, drop_last=False)
    model.eval()
    sq_sum = torch.zeros(7, device=device, dtype=torch.float64)
    count = 0
    frames_seen = 0
    for i, batch in enumerate(loader):
        if i >= n_frames:
            break
        frames_seen += 1
        batch = train_utils.to_device(batch, device)
        out = model(batch['ego'])
        lab = batch['ego']['label_dict']
        rm = out['rm'].permute(0, 2, 3, 1).reshape(-1, 7)
        tgt = lab['targets'].reshape(-1, 7)
        pos = lab['pos_equal_one'].reshape(-1) > 0
        if pos.any():
            r = rm[pos] - tgt[pos]
            r[:, 6] = torch.sin(r[:, 6])
            r = r[torch.isfinite(r).all(dim=1)]
            sq_sum += r.double().pow(2).sum(dim=0)
            count += r.shape[0]
    if count == 0:
        raise RuntimeError('No finite positive-anchor residuals for noise estimation.')
    noise_var = (sq_sum / count).float()
    print(f'[MC] Observation noise variance from {frames_seen} '
          f'training frames [x,y,z,h,w,l,sin(yaw)]: '
          f'{[round(v, 6) for v in noise_var.tolist()]}')
    return noise_var


def test_parser():
    """Read the command-line options: the normal OpenCOOD ones plus
    --mc_passes, --seed, --regression_variance and --noise_frames."""
    parser = argparse.ArgumentParser(description="Post-fusion MC Dropout inference")
    parser.add_argument('--model_dir', type=str, required=True,
                        help='Continued training path')
    parser.add_argument('--fusion_method', required=True, type=str,
                        default='late',
                        help='nofusion, late, early or intermediate')
    parser.add_argument('--show_vis', action='store_true',
                        help='whether to show image visualization result')
    parser.add_argument('--show_sequence', action='store_true',
                        help='whether to show video visualization result.'
                             'it can note be set true with show_vis together ')
    parser.add_argument('--save_vis', action='store_true',
                        help='whether to save visualization result')
    parser.add_argument('--save_npy', action='store_true',
                        help='whether to save prediction and gt result'
                             'in npy file')
    parser.add_argument('--isSim', action='store_true',
                        help='whether to save prediction and gt result'
                             'in npy file')
    parser.add_argument('--regression_variance', default='total',
                        choices=['total', 'epistemic'],
                        help="'total': MC sample variance + observation noise "
                             "(aleatoric) estimated on training data; "
                             "'epistemic': MC sample variance only.")
    parser.add_argument('--noise_frames', type=int, default=500,
                        help='training frames used to estimate the '
                             'observation noise (total variance only)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed for the dropout masks')
    parser.add_argument('--mc_passes', type=int, default=20,
                        help='number of stochastic MC-Dropout forward '
                             'passes per frame')
    extra_gt.add_argument(parser)
    opt = parser.parse_args()
    if opt.fusion_method == 'intermediate' and opt.mc_passes < 2:
        parser.error('--mc_passes must be at least 2')
    if opt.fusion_method == 'intermediate' and opt.regression_variance == 'total' and opt.noise_frames < 1:
        parser.error('--noise_frames must be positive in total mode')
    return opt


def main():
    """Load the model and evaluate T detection predictions per fused scene."""
    opt = test_parser()
    assert opt.fusion_method in ['late', 'early', 'intermediate', 'nofusion']
    assert not (opt.show_vis and opt.show_sequence), \
        'you can only visualize ' \
        'the results in single ' \
        'image mode or video mode'

    hypes = yaml_utils.load_yaml(None, opt)
    cav_lidar_range = hypes['postprocess']['anchor_args']['cav_lidar_range']

    print('Dataset Building')
    opencood_dataset = build_dataset(hypes, visualize=True, train=False,
                                     isSim=opt.isSim)
    print("DATASET TYPE:", type(opencood_dataset))
    print("Dataset length:", len(opencood_dataset))
    data_loader = DataLoader(opencood_dataset,
                             batch_size=1,
                             num_workers=4,
                             collate_fn=opencood_dataset.collate_batch_test,
                             shuffle=False,
                             pin_memory=False,
                             drop_last=False)

    second_gt = (extra_gt.ExtraGT(hypes, opt.extra_gt_dir, opt.model_dir, opencood_dataset)
                 if opt.extra_gt_dir else None)

    print('Creating Model')
    model = train_utils.create_model(hypes)
    if torch.cuda.is_available():
        model.cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('Loading Model from checkpoint')
    saved_path = opt.model_dir
    _, model = train_utils.load_saved_model(saved_path, model)

    mc_passes = opt.mc_passes
    torch.manual_seed(opt.seed)

    # Measure the noise with dropout still OFF (the model is in eval mode
    # here), before enable_mc_dropout() switches it on.
    noise_var_map = None
    if opt.fusion_method == 'intermediate' and \
            opt.regression_variance == 'total':
        noise_var = estimate_noise_var(model, hypes, device, opt.noise_frames)

    if opt.fusion_method == 'intermediate':
        enable_mc_dropout(model)
    else:
        model.eval()

    # Same IoU thresholds (0.3 / 0.5 / 0.7) as the baseline, VN and Laplace scripts.
    result_stat = {0.5: {'tp': [], 'fp': [], 'gt': 0},
                   0.3: {'tp': [], 'fp': [], 'gt': 0},
                   0.7: {'tp': [], 'fp': [], 'gt': 0}}

    if opt.show_sequence:
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        vis.get_render_option().background_color = [0.05, 0.05, 0.05]
        vis.get_render_option().point_size = 1.0
        vis.get_render_option().line_width = 10
        vis.get_render_option().show_coordinate_frame = True
        vis_pcd = o3d.geometry.PointCloud()
        vis_aabbs_gt = []
        vis_aabbs_pred = []
        for _ in range(500):
            vis_aabbs_gt.append(o3d.geometry.TriangleMesh())
            vis_aabbs_pred.append(o3d.geometry.TriangleMesh())

    # Regression ECE + NLL on positive anchors (encoded box values).
    reg_calibration = RegressionCalibrationAccumulator(n_reg_levels=10)

    # One npz file per frame, for the uncertainty plots.
    visualization_npz_dir = os.path.join(opt.model_dir, 'visualization_npz_mc')
    os.makedirs(visualization_npz_dir, exist_ok=True)

    for i, batch_data in enumerate(data_loader):
        frame_start = time.time()
        print(f'\n===== Frame {i}/{len(data_loader)} =====', flush=True)
        with torch.no_grad():
            if device.type == 'cuda':
                torch.cuda.synchronize()
            batch_data = train_utils.to_device(batch_data, device)
            if second_gt is not None:
                second_gt.next_frame(batch_data, device)
            if opt.fusion_method == 'nofusion':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_no_fusion(batch_data,
                                                       model,
                                                       opencood_dataset)

            elif opt.fusion_method == 'late':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_late_fusion(batch_data,
                                                         model,
                                                         opencood_dataset)
            elif opt.fusion_method == 'early':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_early_fusion(batch_data,
                                                          model,
                                                          opencood_dataset)
            elif opt.fusion_method == 'intermediate':
                # ==========================================================
                # MC Dropout: average per anchor, then run NMS once.
                # This measures anchor-level variability; it does not measure
                # how often a post-NMS object disappears across individual runs.
                # Extract fused features once and repeat only the detection stage.
                psm_stack, rm_stack = collect_mc_samples(
                    model, batch_data['ego'], mc_passes)
                # Shapes: [T,B,A,H,W] and [T,B,7*A,H,W].
                # Convert logits to probabilities BEFORE averaging. The mean
                # probability is generally not sigmoid(mean of logits).
                cls_prob_samples = torch.sigmoid(psm_stack)
                mean_cls_prob = cls_prob_samples.mean(dim=0)
                var_cls_prob = cls_prob_samples.var(dim=0, unbiased=False)

                mean_rm = rm_stack.mean(dim=0)
                var_rm_epistemic = rm_stack.var(
                    dim=0, unbiased=False
                )

                # Retain the user's actual arithmetic regression statistics,
                # including the yaw channel. No experimental circular code.
                # All variance values use denominator T (unbiased=False).
                var_rm = var_rm_epistemic
                if opt.regression_variance == 'total':
                    if noise_var_map is None:
                        # rm channel = anchor * 7 + box value
                        n_anchor_rm = var_rm.shape[1] // 7
                        noise_var_map = noise_var.repeat(n_anchor_rm).view(
                            1, -1, 1, 1)
                    var_rm = var_rm_epistemic + noise_var_map

                reg_calibration.update(
                    reg_mean=mean_rm,
                    reg_var=var_rm,
                    batch_data=batch_data,
                )
                if second_gt is not None:
                    second_gt.update_calibration(mean_rm, var_rm)

                # One NMS on the mean result. The variance goes through the same score
                # threshold / NMS / range filter, so each final box keeps the variance
                # of its anchor (same as VN and Laplace). Boxes and scores are the same
                # as post_process gives.
                bayes_psm = probability_to_logit(mean_cls_prob)
                output_dict_mean = {'ego': {
                    'psm': bayes_psm, 'rm': mean_rm,
                    'rm_var': var_rm.expand_as(mean_rm)}}

                pred_box_tensor, pred_score, pred_var_tensor, gt_box_tensor = \
                    opencood_dataset.post_process_with_variance(
                        batch_data, output_dict_mean)

            else:
                raise NotImplementedError('Only early, late and intermediate'
                                          'fusion is supported.')

            if opt.fusion_method != 'intermediate':
                pred_var_tensor = None

            # ==========================================================
            # Save one npz file for the uncertainty plots (MC-dropout).
            # This only saves values computed above; it does not change the results.
            # ==========================================================
            if opt.fusion_method == 'intermediate':
                pcd_np = batch_data['ego']['origin_lidar'][0]
                if isinstance(pcd_np, torch.Tensor):
                    pcd_np = pcd_np.detach().cpu().numpy()
                else:
                    pcd_np = np.asarray(pcd_np)

                pred_np = (pred_box_tensor.detach().cpu().numpy()
                           if pred_box_tensor is not None
                           else np.empty((0, 8, 3), dtype=np.float32))
                gt_np = (gt_box_tensor.detach().cpu().numpy()
                         if gt_box_tensor is not None
                         else np.empty((0, 8, 3), dtype=np.float32))
                score_np = (pred_score.detach().cpu().numpy()
                            if pred_score is not None
                            else np.empty((0,), dtype=np.float32))

                np.savez_compressed(
                    os.path.join(visualization_npz_dir, f"{i:05d}.npz"),
                    method=np.asarray("MC Dropout"),
                    pcd=pcd_np,
                    gt_boxes=gt_np,
                    pred_boxes=pred_np,
                    pred_scores=score_np,
                    classification_uncertainty=var_cls_prob.detach().cpu().numpy(),
                    regression_uncertainty=var_rm.detach().cpu().numpy(),
                    cls_variance=var_cls_prob.detach().cpu().numpy(),
                    reg_variance=var_rm.detach().cpu().numpy(),
                    epistemic_reg_variance=var_rm_epistemic.detach().cpu().numpy(),
                    mean_cls_prob=mean_cls_prob.detach().cpu().numpy(),
                    mc_passes=np.asarray(mc_passes, dtype=np.int32),
                    cav_lidar_range=np.asarray(cav_lidar_range, dtype=np.float32),
                )
            # ==========================================================

            eval_utils.caluclate_tp_fp(pred_box_tensor, pred_score,
                                       gt_box_tensor, result_stat, 0.5)
            eval_utils.caluclate_tp_fp(pred_box_tensor, pred_score,
                                       gt_box_tensor, result_stat, 0.3)
            eval_utils.caluclate_tp_fp(pred_box_tensor, pred_score,
                                       gt_box_tensor, result_stat, 0.7)
            if second_gt is not None:
                second_gt.score(pred_box_tensor, pred_score)

            if opt.save_npy:
                npy_save_path = os.path.join(opt.model_dir, 'npy_mc')
                if not os.path.exists(npy_save_path):
                    os.makedirs(npy_save_path)
                infrence_utils.save_prediction_gt_with_variance(
                    pred_box_tensor,
                    gt_box_tensor,
                    batch_data['ego']['origin_lidar'][0],
                    i,
                    npy_save_path,
                    pred_var_tensor=pred_var_tensor,
                    pred_score=pred_score)

            if opt.show_vis or opt.save_vis:
                vis_save_path = ''
                if opt.save_vis:
                    vis_save_path = os.path.join(opt.model_dir, 'vis')
                    if not os.path.exists(vis_save_path):
                        os.makedirs(vis_save_path)
                    vis_save_path = os.path.join(vis_save_path, '%05d.png' % i)

                opencood_dataset.visualize_result(pred_box_tensor,
                                                  gt_box_tensor,
                                                  batch_data['ego'][
                                                      'origin_lidar'][0],
                                                  opt.show_vis,
                                                  vis_save_path,
                                                  dataset=opencood_dataset)

            if opt.show_sequence:
                pcd, pred_o3d_box, gt_o3d_box = \
                    vis_utils.visualize_inference_sample_dataloader(
                        pred_box_tensor,
                        gt_box_tensor,
                        batch_data['ego']['origin_lidar'][0],
                        vis_pcd,
                        mode='constant'
                    )
                if i == 0:
                    vis.add_geometry(pcd)
                    vis_utils.linset_assign_list(vis, vis_aabbs_pred,
                                                 pred_o3d_box, update_mode='add')
                    vis_utils.linset_assign_list(vis, vis_aabbs_gt,
                                                 gt_o3d_box, update_mode='add')

                vis_utils.linset_assign_list(vis, vis_aabbs_pred, pred_o3d_box)
                vis_utils.linset_assign_list(vis, vis_aabbs_gt, gt_o3d_box)
                vis.update_geometry(pcd)
                vis.poll_events()
                vis.update_renderer()
                time.sleep(0.001)

    if reg_calibration.nll_count == 0:
        # no box variance for the other fusion types
        eval_utils.eval_final_results(result_stat, opt.model_dir)
    else:
        eval_utils.eval_final_results(result_stat, opt.model_dir,
                                      reg_calibration.summary())
    if second_gt is not None:
        second_gt.finish()
    if opt.show_sequence:
        vis.destroy_window()


if __name__ == '__main__':
    main()