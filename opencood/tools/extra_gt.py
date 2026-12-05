"""
Score the same predictions against a second label set ("one pass").

Used for UrbanIng-V2X, which has two label sets on the same point clouds:
with two-wheelers (validate_dir in the config) and without (--extra_gt_dir).
The model only sees the point clouds, so its predictions do not depend on the
labels. Instead of running the whole inference twice, the inference scripts
run the model once per frame and score its output against both label sets.

How it works
------------
- A second test dataset is built from the same config, with validate_dir set
  to --extra_gt_dir. It is read frame by frame next to the main dataset
  (same order, both use shuffle=False).
- For every frame both datasets are checked to be the same frame: same number
  of vehicles, same vehicle poses (pairwise_t_matrix) and same number of
  non-empty pillars. If not, the script stops. (The point features themselves
  are not compared: the loader shuffles the points of every frame at random,
  intermediate_fusion_dataset.py shuffle_points, so they are never bit-equal.
  Only the main loader's input goes into the model.)
- The second label set gives its own ground-truth boxes (for AP / TP / FP)
  and its own anchor targets (for regression ECE / NLL).
- The results go to <out_dir>/extra_gt_<name of --extra_gt_dir>/eval.yaml.

Without --extra_gt_dir nothing changes in the inference scripts.
"""
import copy
import os

import torch
from torch.utils.data import DataLoader

from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
from opencood.utils import eval_utils
from metrics.calibration_utils import RegressionCalibrationAccumulator


def add_argument(parser):
    """Add the --extra_gt_dir option to an argparse parser."""
    parser.add_argument(
        '--extra_gt_dir', type=str, default=None,
        help='optional second label folder with the same frames and point '
             'clouds as validate_dir; the same predictions are also scored '
             'against it (results in <out_dir>/extra_gt_<folder name>/)')


def _same_tensors(a, b):
    """True if two nested dicts / lists of tensors are exactly equal."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_tensors(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_tensors(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b.to(a.device))
    return True


class ExtraGT:
    """Second label set, read next to the main test loader."""

    def __init__(self, hypes, extra_gt_dir, out_dir, main_dataset, num_workers=8):
        extra_gt_dir = os.path.abspath(extra_gt_dir)
        hypes_extra = copy.deepcopy(hypes)
        hypes_extra['validate_dir'] = extra_gt_dir
        print(f'[extra_gt] Second label set: {extra_gt_dir}')
        self.dataset = build_dataset(hypes_extra, visualize=False, train=False)
        if len(self.dataset) != len(main_dataset):
            raise ValueError(
                f'[extra_gt] {len(self.dataset)} frames in {extra_gt_dir}, but '
                f'{len(main_dataset)} in validate_dir: not the same frames.')
        self.loader = iter(DataLoader(self.dataset, batch_size=1,
                                      num_workers=num_workers,
                                      collate_fn=self.dataset.collate_batch_test,
                                      shuffle=False, pin_memory=False,
                                      drop_last=False,
                                      # own generator: does not use the global random
                                      # state, so MC-dropout / Laplace samples stay the same
                                      generator=torch.Generator()))
        self.out_dir = os.path.join(out_dir, 'extra_gt_' + os.path.basename(extra_gt_dir.rstrip(os.sep)))
        os.makedirs(self.out_dir, exist_ok=True)
        self.result_stat = {0.5: {'tp': [], 'fp': [], 'gt': 0},
                            0.3: {'tp': [], 'fp': [], 'gt': 0},
                            0.7: {'tp': [], 'fp': [], 'gt': 0}}
        self.reg_calibration = RegressionCalibrationAccumulator(n_reg_levels=10)
        self.batch = None

    def next_frame(self, main_batch, device):
        """Read the next frame of the second label set; check it has the same input."""
        batch = train_utils.to_device(next(self.loader), device)
        a, b = main_batch['ego'], batch['ego']
        same_frame = (
            _same_tensors(a['record_len'], b['record_len'])
            and _same_tensors(a['pairwise_t_matrix'], b['pairwise_t_matrix'])
            and a['processed_lidar']['voxel_coords'].shape
            == b['processed_lidar']['voxel_coords'].shape)
        if not same_frame:
            raise ValueError('[extra_gt] The two label sets do not give the same '
                             'frame (vehicles, poses or pillars differ).')
        self.batch = batch
        return batch

    def gt_boxes(self):
        """Ground-truth boxes (8 corners) of the current frame in the second label set."""
        return self.dataset.post_processor.generate_gt_bbx(self.batch)

    def score(self, pred_box_tensor, pred_score):
        """AP / TP / FP counting at IoU 0.3 / 0.5 / 0.7 against the second label set."""
        gt_box_tensor = self.gt_boxes()
        for thr in (0.5, 0.3, 0.7):
            eval_utils.caluclate_tp_fp(pred_box_tensor, pred_score, gt_box_tensor,
                                       self.result_stat, thr)

    def update_calibration(self, reg_mean, reg_var):
        """Regression ECE / NLL against the anchor targets of the second label set."""
        self.reg_calibration.update(reg_mean=reg_mean, reg_var=reg_var,
                                    batch_data=self.batch)

    def finish(self):
        """Write eval.yaml for the second label set."""
        print(f'[extra_gt] Results for the second label set -> {self.out_dir}')
        if self.reg_calibration.nll_count == 0:
            eval_utils.eval_final_results(self.result_stat, self.out_dir)
        else:
            eval_utils.eval_final_results(self.result_stat, self.out_dir,
                                          self.reg_calibration.summary())
