"""
Test a variance-network (VN) detector.

A variance network has one extra 1x1-conv head, ``reg_var_head``. For each
of the 7 box values of every anchor it predicts a log-variance (output
"rm_logvar", same shape as "rm"). It is trained with the beta-NLL loss
(point_pillar_VN_loss_NLL.py) or the Energy Score loss
(point_pillar_VN_loss_ES.py). The variance is

    var = exp(clamp(rm_logvar, log_var_min, log_var_max))

This is noise (aleatoric) uncertainty from ONE normal forward pass; there
is no random sampling. The limits come from the loss config, so the
variance is the same as in training.

For every V2V4Real test frame this script
1. runs the model once and gives mean and variance to the regression ECE /
   NLL calculation (positive anchors),
2. post-processes the same output as normal OpenCOOD inference; each final
   box keeps the variance of its anchor,
3. counts AP / TP / FP at IoU 0.3 / 0.5 / 0.7 and writes eval.yaml to
   --model_dir; one npz file per frame goes to visualization_npz_vn/.

For a normal model without rm_logvar, only AP / TP / FP are reported.

Usage
-----
    python opencood/tools/inference_vn.py --model_dir opencood/logs/<vn_run> \
        --fusion_method intermediate
"""
import argparse
import os
import time
from collections import OrderedDict

import torch
import open3d as o3d
from torch.utils.data import DataLoader
import numpy as np

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils, infrence_utils, extra_gt
from opencood.data_utils.datasets import build_dataset
from opencood.visualization import vis_utils
from opencood.utils import eval_utils
from metrics.calibration_utils import RegressionCalibrationAccumulator


def test_parser():
    """Read the normal OpenCOOD test options."""
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument('--model_dir', type=str, required=True,
                        help='Continued training path')
    parser.add_argument('--fusion_method', required=True, type=str,
                        default='late',
                        help='nofusion, late, early or intermediate')
    parser.add_argument('--show_vis', action='store_true',
                        help='whether to show image visualization result')
    parser.add_argument('--show_sequence', action='store_true',
                        help='whether to show video visualization result.'
                             'it cannot be set true with show_vis together')
    parser.add_argument('--save_vis', action='store_true',
                        help='whether to save visualization result')
    parser.add_argument('--save_npy', action='store_true',
                        help='whether to save prediction and gt result in npy file')
    parser.add_argument('--isSim', action='store_true',
                        help='whether the dataset is simulation dataset')
    extra_gt.add_argument(parser)
    opt = parser.parse_args()
    return opt


def main():
    """Test a VN model on the test set (see the top of this file)."""
    opt = test_parser()

    assert opt.fusion_method in ['late', 'early', 'intermediate', 'nofusion']
    assert not (opt.show_vis and opt.show_sequence), \
        'you can only visualize the results in single image mode or video mode'

    hypes = yaml_utils.load_yaml(None, opt)
    cav_lidar_range = hypes['postprocess']['anchor_args']['cav_lidar_range']
    # Limit the log-variance in the same way as the VN losses do in training
    loss_args = hypes.get('loss', {}).get('args', {})
    logvar_min = loss_args.get('log_var_min', -7.0)
    logvar_max = loss_args.get('log_var_max', 7.0)

    print('Dataset Building')
    opencood_dataset = build_dataset(hypes, visualize=True, train=False,
                                     isSim=opt.isSim)

    data_loader = DataLoader(opencood_dataset,
                             batch_size=1,
                             num_workers=16,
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
    model.eval()

    # Counters for the evaluation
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

    # Regression ECE + NLL on positive anchors, in encoded target space.
    reg_calibration = RegressionCalibrationAccumulator(n_reg_levels=10)

    # One npz file per frame, for the uncertainty plots.
    # Run this script once for the beta-NLL model and once for the ES model.
    visualization_npz_dir = os.path.join(opt.model_dir, 'visualization_npz_vn')
    os.makedirs(visualization_npz_dir, exist_ok=True)

    for i, batch_data in enumerate(data_loader):
        print(i)

        with torch.no_grad():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            batch_data = train_utils.to_device(batch_data, device)
            if second_gt is not None:
                second_gt.next_frame(batch_data, device)

            output = model(batch_data['ego'])

            # VN variance = exp(clamped log-variance); only VN models have it
            var = None
            if 'rm_logvar' in output:
                rlogvar = torch.clamp(output['rm_logvar'],
                                      min=logvar_min, max=logvar_max)
                var = torch.exp(rlogvar)
                reg_calibration.update(reg_mean=output['rm'], reg_var=var,
                                       batch_data=batch_data)
                if second_gt is not None:
                    second_gt.update_calibration(output['rm'], var)

            pred_var_tensor = None
            if opt.fusion_method == 'intermediate':
                # reuse the output above; each final box keeps the variance
                # of its anchor
                pred_box_tensor, pred_score, pred_var_tensor, gt_box_tensor = \
                    opencood_dataset.post_process_with_variance(
                        batch_data, OrderedDict(ego=output))
                if pred_var_tensor is not None:
                    # post_process_with_variance uses exp(rm_logvar) without
                    # limits; apply the same limits as above
                    pred_var_tensor = pred_var_tensor.clamp(
                        min=float(np.exp(logvar_min)),
                        max=float(np.exp(logvar_max)))
            elif opt.fusion_method == 'nofusion':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_no_fusion(batch_data, model,
                                                       opencood_dataset)
            elif opt.fusion_method == 'late':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_late_fusion(batch_data, model,
                                                         opencood_dataset)
            else:
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_early_fusion(batch_data, model,
                                                          opencood_dataset)

            # One npz file per frame for the uncertainty plots. A VN model
            # only has box uncertainty, so there is no class uncertainty map.
            if var is not None:
                def to_np(x, empty_shape):
                    if x is None:
                        return np.empty(empty_shape, dtype=np.float32)
                    return x.detach().cpu().numpy() if torch.is_tensor(x) \
                        else np.asarray(x)

                var_np = var.detach().cpu().numpy()
                np.savez_compressed(
                    os.path.join(visualization_npz_dir, f"{i:05d}.npz"),
                    method=np.asarray("Variance Network"),
                    pcd=to_np(batch_data['ego']['origin_lidar'][0], (0, 4)),
                    gt_boxes=to_np(gt_box_tensor, (0, 8, 3)),
                    pred_boxes=to_np(pred_box_tensor, (0, 8, 3)),
                    pred_scores=to_np(pred_score, (0,)),
                    regression_uncertainty=var_np,
                    reg_variance=var_np,
                    rm_var=var_np,
                    rm_logvar=rlogvar.detach().cpu().numpy(),
                    cav_lidar_range=np.asarray(cav_lidar_range, dtype=np.float32),
                )

            for iou in (0.5, 0.3, 0.7):
                eval_utils.caluclate_tp_fp(pred_box_tensor, pred_score,
                                           gt_box_tensor, result_stat, iou)
            if second_gt is not None:
                second_gt.score(pred_box_tensor, pred_score)

            if opt.save_npy:
                # Use the folder 'npy_vn' (not 'npy') so files from inference_mc.py or
                # inference.py in the same --model_dir are not overwritten.
                npy_save_path = os.path.join(opt.model_dir, 'npy_vn')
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
                                                  batch_data['ego']['origin_lidar'][0],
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

                    vis_utils.linset_assign_list(vis,
                                                 vis_aabbs_pred,
                                                 pred_o3d_box,
                                                 update_mode='add')

                    vis_utils.linset_assign_list(vis,
                                                 vis_aabbs_gt,
                                                 gt_o3d_box,
                                                 update_mode='add')

                vis_utils.linset_assign_list(vis,
                                             vis_aabbs_pred,
                                             pred_o3d_box)

                vis_utils.linset_assign_list(vis,
                                             vis_aabbs_gt,
                                             gt_o3d_box)

                vis.update_geometry(pcd)
                vis.poll_events()
                vis.update_renderer()
                time.sleep(0.001)

    if reg_calibration.nll_count == 0:
        print('No VN regression variance found (baseline model?): '
              'reporting AP / TP / FP only.')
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