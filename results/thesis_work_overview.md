# Thesis work overview: uncertainty estimation for cooperative 3D object detection

*Written 2026-12-01. One file that explains the whole thesis work: the starting code, every config change, the methods,
how runs were trained and tested, and all results. All numbers are read directly from the `eval.yaml` files listed in
section 10.*

---

## 1. Goal in one paragraph

Cooperative (vehicle-to-vehicle, V2V) 3D detectors share LiDAR features between cars and output boxes with a confidence
score. They do **not** say how sure they are about the **box position and size**. The thesis adds that: every predicted box
also gets a **variance** (an "error bar") for each of its 7 values (x, y, z, h, w, l, yaw). Four uncertainty methods are
added to three detectors. The detectors are trained **only on simulation (OPV2V)** and tested on **two real datasets
(V2V4Real, UrbanIng-V2X)**. So the thesis also measures how well detection and uncertainty survive the
**sim-to-real** gap.

---

## 2. Starting point: the V2V4Real repository

| Item | Value |
|---|---|
| Original code | [`ucla-mobility/V2V4Real`](https://github.com/ucla-mobility/V2V4Real), last upstream commit `5a821e1` (2024-08-14). The thesis fork starts here (`git merge-base`) |
| Built on | [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) |
| Backbone (all detectors) | PointPillars, intermediate fusion |
| What stays unchanged | PointPillars backbone, fusion modules (`sub_modules/`), other datasets and pre-processors, `train_utils.py`, `pcd_utils.py`. **The detector architectures are unchanged** |
| Evaluation check | The evaluation code reproduces the V2V4Real paper's Table 3 exactly when run on the authors' own checkpoints (verified 2026-10-25) |

### 2.1 What was changed in the original code

| File | What changed | Why |
|---|---|---|
| `opencood/data_utils/datasets/intermediate_fusion_dataset.py` | `isSim` is taken from the config field `dataset:` (`opv2v` or `v2v4real`); new `post_process_with_variance()` | correct label handling for sim vs real; uncertainty output |
| `opencood/data_utils/post_processor/voxel_postprocessor.py` | new `post_process_with_variance()`: carries the per-anchor variance through box decoding and NMS | every final box keeps its 7 variances |
| `opencood/utils/eval_utils.py` | AP, TP and FP at IoU 0.3 / 0.5 / 0.7; also writes the uncertainty metrics | all reported numbers |
| `opencood/tools/inference.py` | AP@0.7 and TP / FP output; same detection path as the original | baseline tests |
| `opencood/tools/infrence_utils.py` | inference and saving with variance | uncertainty tests |
| `opencood/tools/train.py` | optional multi-GPU (single-GPU training unchanged) | training |
| `opencood/data_utils/datasets/basedataset.py`, `post_processor/base_postprocessor.py`, `utils/box_utils.py`, `loss/point_pillar_loss.py` | opt-in switches (`shuffle_cav`, `gt_min_corners`, `neg_all_non_pos`, `speed_from_pose`); **default = original behaviour** | only for the OpenCOOD-recipe retrains (section 9.3) |

### 2.2 New code added

| File(s) | What it does |
|---|---|
| `opencood/uncertainty/diagonal_laplace.py` | diagonal Laplace approximation: GGN / sampled-Fisher curvature, prior precision by marginal likelihood, last-layer and full-network predictive |
| `opencood/tools/compute_laplace.py`, `inference_laplace.py` | fit Laplace on OPV2V train; test with Laplace variances |
| `opencood/tools/inference_vn.py` | test the variance networks |
| `opencood/tools/inference_mc.py` | MC-dropout test (T = 20 passes) |
| `opencood/loss/point_pillar_VN_loss_ES.py`, `point_pillar_VN_loss_NLL.py` | Energy Score loss and β-NLL loss |
| `opencood/loss/point_pillar_VN_loss_base.py` | shared part of both VN losses: baseline class + box loss, plus the uncertainty loss on the positive anchors |
| `opencood/models/*_VN.py`, `*_MC.py` | variance-network and MC-dropout version of each detector (F-Cooper, AttFuse, CoBEVT, V2X-ViT); each VN model is a subclass of its baseline with one extra head |
| `opencood/models/sub_modules/var_head.py` | the variance head of the VN models (1x1 conv, 7 log-variances per anchor, weights 0 and bias -2 at the start) |
| `opencood/models/point_pillar_cobevt.py` | CoBEVT, ported from OpenCOOD |
| `opencood/tools/det_val_loss.py` | OPV2V validation detection loss per checkpoint (checkpoint selection) |
| `metrics/calibration_utils.py`, `metrics/uncertainty_matching_utils.py` | regression ECE and NLL |
| `opencood/tools/visualize_scene_uncertainty.py`, `visualize_object_uncertainty.py` | BEV uncertainty figures |
| `opencood/tools/extra_gt.py` | scores the same predictions against a second label set (UrbanIng-V2X A / B) |
| `opencood/urbaning_v2x/` | download and conversion of UrbanIng-V2X to the V2V4Real format |
| `opencood/tools/find_corner_cases.py` | finds corner-case objects for the figures |

---

## 3. Data

### 3.1 Datasets and splits

| Dataset | Split | Use | Size (ego frames) |
|---|---|---|---|
| OPV2V (simulation, CARLA) | train | training of all models; Laplace curvature; MC observation noise | 44 scenes, 6,765 frames |
| OPV2V | validate | checkpoint selection only | 9 scenes, 1,980 frames |
| V2V4Real (real) | train / validate | **not used** (sim-to-real: nothing is trained on real data) | – |
| V2V4Real | test | **real test set 1** | 9 scenes, 1,993 frames |
| UrbanIng-V2X (real) | all 34 sequences | **real test set 2**, inference only | 34 sequences, 6,800 frames |

In the V2V4Real test set, 147 of the 1,993 frames have only one car in range (> 70 m apart). There is no train/test leakage
(checked 2026-10-26).

### 3.2 One class: "vehicle"

All models detect one class. The loader drops only `Pedestrian` boxes; every other labelled type is a "vehicle".

| Dataset | Ground truth ("vehicle") |
|---|---|
| OPV2V | every CARLA vehicle |
| V2V4Real test | Car, Truck, Van, Bus, ConcreteTruck (+ 2 two-wheeler boxes) |
| UrbanIng-V2X **B** (main) | Car, Van, Truck, Bus, Trailer, OtherVehicle (two-wheelers left out) |
| UrbanIng-V2X A (extra) | B + Cyclist, Motorcycle, EScooter |

OPV2V has no two-wheelers, and the models detect none of the UrbanIng two-wheelers, so **B is the main number**.

### 3.3 UrbanIng-V2X conversion

Only the two vehicles' LiDARs are used (no infrastructure). Intensity is scaled from 0–255 to 0–1. Boxes are moved from
world coordinates into each vehicle's LiDAR frame. Scripts: `opencood/urbaning_v2x/`.

---

## 4. Detectors

| Detector | Fusion | Paper | Config folder |
|---|---|---|---|
| F-Cooper | max-pooling of BEV features | SEC 2019 | `opencood/hypes_yaml/fcooper/` |
| AttFuse (Attentive Fusion) | per-location self-attention over cars | ICRA 2022 | `opencood/hypes_yaml/attfuse/` |
| CoBEVT | window / grid swap-attention transformer | CoRL 2022 | `opencood/hypes_yaml/cobevt/` |
| V2X-ViT (4th, OpenCOOD-repo recipe `ocd_recipe`) | vision transformer with heterogeneous attention | ECCV 2022 | `opencood/hypes_yaml/v2xvit/` |

---

## 5. YAML changes

### 5.1 Original config → thesis baseline config

The data paths point to OPV2V in every config, and every config has the new field `dataset: opv2v`.
For testing, a copy of the config is set to `dataset: v2v4real` and the test folder (section 7.3).

**F-Cooper** (`hypes_yaml/point_pillar_fcooper.yaml` → `fcooper/point_pillar_fcooper.yaml`):

| Key | Original V2V4Real | Thesis |
|---|---|---|
| `root_dir`, `validate_dir` | `/data/v2vreal/...` | OPV2V train / validate |
| `dataset` | – | `opv2v` |
| `max_cav` | 2 | **5** (OPV2V has up to 5 cars) |
| `voxel_size` | [0.4, 0.4, 8] | **[0.4, 0.4, 4]** |
| `cav_lidar_range` | [-140.8, -38.4, -5, 140.8, 38.4, 3] | **[-140.8, -40, -3, 140.8, 40, 1]** |
| `max_num` | 100 | **120** |
| Training | batch 4, 60 epochs, Adam lr 0.002, cosine with 10 warm-up epochs | unchanged |

**AttFuse** (`hypes_yaml/point_pillar_intermediate_fusion.yaml` → `attfuse/point_pillar_intermediate_fusion.yaml`):

| Key | Original V2V4Real | Thesis |
|---|---|---|
| `root_dir`, `validate_dir`, `dataset` | V2V4Real | OPV2V, `opv2v` |
| `batch_size` | 8 | **4** |
| `epoches` | 30 | **60** |
| `step_size` (multistep) | [15, 40] | **[30, 50]** (scaled to 60 epochs) |
| `max_cav` | – | **5** |
| `voxel_size` | [0.8, 0.8, 4] | **[0.4, 0.4, 4]** (finer OPV2V grid) |
| `cav_lidar_range` | [-140.8, -38.4, -3, 140.8, 38.4, 1] | **[-140.8, -40, -3, 140.8, 40, 1]** |
| `max_num` | 100 | **120** |
| `wild_setting` | `async_overhead: 60` | `async_overhead: 100`, `async_mode: 'sim'` (async stays **off**) |
| Optimiser | Adam lr 0.001 | unchanged |

**CoBEVT** (OpenCOOD `hypes_yaml/point_pillar_cobevt.yaml` → `cobevt/point_pillar_cobevt_baseline.yaml`):

| Key | OpenCOOD | Thesis |
|---|---|---|
| data paths | `/data/s2/opv2v_data/...` | OPV2V copy on `/data/s3/...` |
| `batch_size` | 6 | **4** |
| `compression` | 32 | **0** (no feature compression, like the other detectors) |
| Everything else | Adam lr 0.001, cosine with warm-up, 60 epochs, voxel [0.4, 0.4, 8], `max_num` 300 | unchanged |

**V2X-ViT**: `v2xvit/point_pillar_v2xvit_ocd_recipe.yaml` (the OpenCOOD-repo recipe, see section 9.3): batch 2, 60 epochs,
Adam lr 0.001, multistep LR [15, 50], no augmentation, `max_cav` 5. MC-dropout: `v2xvit/point_pillar_v2xvit_ocd_recipe_MC.yaml`
(only model + `mc_dropout_p: 0.2` changed);
`_ocd_recipe_VN_ES.yaml` / `_ocd_recipe_VN_NLL.yaml` (model `point_pillar_transformer_VN` + VN loss with the same
uncertainty settings as the other detectors; `neg_all_non_pos: true` kept, the VN losses now support this switch). The earlier thesis-recipe V2X-ViT config (batch 4, cosine with warm-up,
augmentation) and its runs were deleted on 2026-12-04; its numbers are kept in section 9.3.

All configs use `score_threshold: 0.2` and `nms_thresh: 0.15` at test time.

### 5.2 Uncertainty config → its own baseline

**Rule: every uncertainty run uses exactly the same training settings as its own baseline. Only the model, the loss and
their arguments change.**

| Config suffix | `model.core_method` | `loss.core_method` | Added arguments |
|---|---|---|---|
| (baseline) | `point_pillar_fcooper` / `point_pillar_intermediate` / `point_pillar_cobevt` | `point_pillar_loss` | – |
| `_VN_ES` | `..._VN` | `point_pillar_VN_loss_ES` | `energy_num_samples: 32`, `unc_weight: 1.0`, `detach_mean: true`, `log_var_min: -7`, `log_var_max: 7` |
| `_VN_NLL` | `..._VN` | `point_pillar_VN_loss_NLL` | `beta_nll: 0.5`, `unc_weight: 1.0`, `detach_mean: true`, `log_var_min: -7`, `log_var_max: 7` |
| `_MC` | `..._MC` | `point_pillar_loss` | `mc_dropout_p: 0.2` |
| `_MC_p07` | `..._MC` | `point_pillar_loss` | `mc_dropout_p: 0.7` |

Small extras: F-Cooper VN configs have `num_bbox_samples: 10` in the model args. The AttFuse baseline config has
`score_threshold: 0.10`, and its VN / MC configs have 0.2. This only affects validation during training; all tests use 0.2.

### 5.3 Reference configs (not the thesis recipe)

| Config | What it is |
|---|---|
| `fcooper/point_pillar_fcooper_opv2v.yaml` | default OpenCOOD F-Cooper recipe: batch 2, **15 epochs**, lr 0.001, multistep [10, 15], `feature_stride` 2 |
| `attfuse/point_pillar_intermediate_fusion_opv2v.yaml` | default OpenCOOD AttFuse recipe (15 epochs) |
| `cobevt/point_pillar_cobevt_baseline_opv2v.yaml` | default OpenCOOD CoBEVT recipe |
| `v2xvit/point_pillar_v2xvit_ocd_recipe.yaml` | retrains with the OpenCOOD-repo recipe (`shuffle_cav: false`, `gt_min_corners: 8`, `neg_all_non_pos: true`) |

### 5.4 Async configs (folder `hypes_yaml/async/`)

Each async config is a copy of its thesis baseline with **only the `name` and the `wild_setting` delay switched on**.
Training recipe, data, model and loss are unchanged. Experiment and results: section 9.4.

| Config | Copied from | Changed keys |
|---|---|---|
| `async/point_pillar_fcooper_async.yaml` | `fcooper/point_pillar_fcooper.yaml` | `name: point_pillar_fcooper_async`; `async: false → true`; `async_mode: 'sim'` added (`async_overhead: 100` was already there) |
| `async/point_pillar_intermediate_fusion_async.yaml` | `attfuse/point_pillar_intermediate_fusion.yaml` | `name: point_pillar_attfuse_async`; `async: false → true` (`async_mode: 'sim'` and `async_overhead: 100` were already there) |

There is no CoBEVT async config: CoBEVT is not part of the async experiment.

---

## 6. Uncertainty methods

| Method | Type of uncertainty | Training needed | How it works |
|---|---|---|---|
| **Laplace, last layer** | model (epistemic) + noise | no retraining; post-hoc fitting step on OPV2V train (one pass, weights not changed) | Fits a Gaussian over the weights of the detection heads around the trained weights. Curvature: **GGN** (generalized Gauss-Newton), diagonal. Prior precision chosen automatically by marginal likelihood. Fitted on OPV2V train |
| **Laplace, full network** | model (epistemic) + noise | no retraining; post-hoc fitting step on OPV2V train (one pass with backward passes, weights not changed) | Same, over **all** weights. Curvature: **sampled Fisher**, diagonal. Predictive variance from 200 weight samples, pushed through the linearised network (forward-mode JVP) |
| **Variance network, ES** | data noise (aleatoric) | full training (60 epochs) with the new head and loss | Extra head predicts log-variance per box value. Loss = baseline SmoothL1 + Energy Score (32 samples). `detach_mean` stops the uncertainty loss from moving the box itself; log-variance clamped to [−7, 7] |
| **Variance network, β-NLL** | data noise (aleatoric) | full training (60 epochs) with the new head and loss | Same head; loss = baseline SmoothL1 + β-NLL with β = 0.5 (Seitzer et al. 2022) |
| **MC-dropout** | model (epistemic) + noise | full training (60 epochs) of a model with dropout | Dropout stays on at test time; T = 20 passes. Variance = spread over the 20 passes + observation noise (mean squared error on 500 OPV2V train frames). Two dropout rates: p = 0.2 and p = 0.7 |

For the Laplace runs, the total variance = Laplace variance + observation noise measured on OPV2V train.

**What "no retraining" means for Laplace.** Laplace is applied **after** training, to the trained baseline checkpoint.
Its weights are **never changed** (no optimizer step, no extra epochs). But Laplace is **not free**: it needs the
training data and an extra fitting step (`compute_laplace.py`):
- one pass over OPV2V train to compute the curvature: GGN of the heads (last layer), or sampled Fisher with backward
  passes (full network);
- the prior precision is tuned by maximising the marginal likelihood;
- the observation noise is measured on 500 OPV2V train frames.

This step is much cheaper than training: one pass over the training set, against 60 epochs of full training for
the variance networks and MC-dropout. The correct wording is therefore "no retraining, but a post-hoc fitting step on
the training data", **not** "no training needed".

**Removed from the thesis:** VN + Laplace combinations (removed 2026-11-23); Laplace "last module" scope (2026-10-14);
empirical-Fisher (EF) curvature ablation (done, code removed 2026-11-04).

---

## 7. Training and evaluation protocol

### 7.1 Train

```shell
python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/<detector>/<config>.yaml
```

Every run trains for 60 epochs on OPV2V train and saves one checkpoint per epoch.

### 7.2 Choose the checkpoint

Lowest **OPV2V validation detection loss** (classification + box regression) among epochs 31–60
(`opencood/tools/det_val_loss.py`). For variance networks, only the detection part of the loss is used, so the choice is
comparable to the baseline. V2V4Real is never used to pick a checkpoint.
For the V2X-ViT `ocd_recipe` run the minimum of the whole run lies before this window (ckpt 17); see section 9.3.

### 7.3 Test

A test folder holds the chosen checkpoint plus a copy of `config.yaml` with `dataset: v2v4real` and
`validate_dir: <v2v4real>/test`. Score threshold 0.2.

| Method | Command |
|---|---|
| Baseline | `inference.py --model_dir <test_folder> --fusion_method intermediate` |
| VN-ES / VN-β-NLL | `inference_vn.py ...` |
| MC-dropout | `inference_mc.py ... --mc_passes 20` |
| Laplace | `compute_laplace.py --param_scope heads\|full` then `inference_laplace.py --param_scope heads\|full` |
| UrbanIng-V2X | same, `validate_dir` = `test_with_2w` plus `--extra_gt_dir .../test_no_2w` (A and B in one pass) |

### 7.4 Metrics (only these five are reported)

| Metric | Question | Better |
|---|---|---|
| AP@0.3 / 0.5 / 0.7 | Are the boxes correct? | higher |
| TP / FP | How many boxes match a real vehicle, and how many don't? | more TP, fewer FP |
| Regression ECE | Are the error bars the right size? | lower |
| NLL | How likely are the true boxes under the predicted Gaussian (accuracy and uncertainty together)? | lower |

Regression ECE and NLL are computed on the positive anchors in the encoded regression space (x, y, z, h, w, l, sin of the
yaw error), with a Gaussian per value. NLL is summed over the 7 values and averaged per box.

---

## 8. Runs

| Detector | Method | Training run folder | Best epoch |
|---|---|---|---|
| F-Cooper | Baseline (+ both Laplace) | `saved_logs/point_pillar_fcooper_baseline_2026_09_24_17_40_14` | 59 |
| F-Cooper | VN-ES | `saved_logs/point_pillar_fcooper_VN_es_Exp7_2026_09_27_10_24_43` | 54 |
| F-Cooper | VN-β-NLL | `saved_logs/point_pillar_fcooper_VN_betanll_Exp8_2026_09_28_04_19_45` | 59 |
| F-Cooper | MC p = 0.2 | `saved_logs/point_pillar_fcooper_MC_Exp1_2026_09_28_20_55_32` | 52 |
| F-Cooper | MC p = 0.7 | `saved_logs/point_pillar_fcooper_MC_p07_2026_10_25_14_27_48` | 58 |
| AttFuse | Baseline (+ both Laplace) | `saved_logs/point_pillar_attfuse_baseline_Exp2_2026_10_03_08_30_30` | 51 |
| AttFuse | VN-ES | `saved_logs/point_pillar_attfuse_VN_es_Exp1_2026_10_02_02_43_20` | 55 |
| AttFuse | VN-β-NLL | `saved_logs/point_pillar_attfuse_VN_betanll_Exp1_2026_09_30_18_32_16` | 56 |
| AttFuse | MC p = 0.2 | `saved_logs/point_pillar_attfuse_MC_Exp1_2026_10_05_00_09_24` | 58 |
| AttFuse | MC p = 0.7 | `saved_logs/point_pillar_attfuse_MC_p07_2026_10_25_14_27_48` | 59 |
| CoBEVT | Baseline (+ both Laplace) | `saved_logs/point_pillar_cobevt_baseline_2026_10_06_08_27_32` | 56 |
| CoBEVT | VN-ES | `saved_logs/point_pillar_cobevt_VN_es_Exp1_2026_10_19_17_49_13` | 60 |
| CoBEVT | VN-β-NLL | `saved_logs/point_pillar_cobevt_VN_betanll_Exp1_2026_10_11_20_21_05` | 49 |
| CoBEVT | MC p = 0.2 | `saved_logs/point_pillar_cobevt_MC_Exp1_2026_10_21_06_50_58` | 46 |
| CoBEVT | MC p = 0.7 | `saved_logs/point_pillar_cobevt_MC_p07_2026_10_26_20_31_53` | 60 |
| V2X-ViT | Baseline (OpenCOOD-repo recipe, retrained in this repo) | `saved_logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03` | 31 |

`saved_logs/` = `/data/s2/aziya_master/saved_logs/`. Laplace outputs are in `saved_logs/point_pillar_<det>_baseline_ep<N>_laplace_{ggn,full}/`
(`ggn` = last layer).

---

## 9. Results

### 9.1 Main result: train OPV2V → test V2V4Real (21 runs)

V2V4Real test, 1,993 frames, best checkpoint of each run, score threshold 0.2. ΔAP@0.5 = AP points against the detector's
own baseline. Reg. ECE and NLL are not defined for baselines (no variance).

| Detector | Method | Epoch | AP@0.3 ↑ | AP@0.5 ↑ | AP@0.7 ↑ | ΔAP@0.5 | TP ↑ / FP ↓ @0.3 | TP ↑ / FP ↓ @0.5 | TP ↑ / FP ↓ @0.7 | Reg. ECE ↓ | NLL ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F-Cooper | Baseline | 59 | <span style="color:#1a9e2f">0.521</span> | <span style="color:#1a9e2f">0.462</span> | <span style="color:#1a9e2f">0.158</span> | – | 20,146 / 4,943 | 18,966 / 6,123 | 11,080 / 14,009 | – | – |
| F-Cooper | Baseline + Laplace, last layer | 59 | <span style="color:#1a9e2f">0.521</span> | <span style="color:#1a9e2f">0.462</span> | <span style="color:#1a9e2f">0.158</span> | ±0.0 | 20,160 / 4,950 | 18,981 / 6,129 | 11,069 / 14,041 | 0.143 | 59.00 |
| F-Cooper | Baseline + Laplace, full network | 59 | 0.514 | 0.454 | 0.153 | −0.8 | <span style="color:#1a9e2f">20,467</span> / 5,778 | <span style="color:#1a9e2f">19,235</span> / 7,010 | <span style="color:#1a9e2f">11,165</span> / 15,080 | 0.125 | 22.42 |
| F-Cooper | VN-ES | 54 | 0.474 | 0.417 | 0.141 | −4.4 | 19,760 / 6,765 | 18,539 / 7,986 | 10,664 / 15,861 | 0.126 | 18.09 |
| F-Cooper | VN-β-NLL | 59 | 0.379 | 0.342 | 0.152 | −12.0 | 15,032 / 4,164 | 14,277 / 4,919 | 9,506 / <span style="color:#1a9e2f">9,690</span> | 0.113 | 10.42 |
| F-Cooper | MC-dropout p = 0.2 | 52 | 0.441 | 0.381 | 0.129 | −8.0 | 16,946 / 4,044 | 15,766 / 5,224 | 8,934 / 12,056 | 0.140 | 30.78 |
| F-Cooper | MC-dropout p = 0.7 | 58 | 0.462 | 0.407 | 0.110 | −5.5 | 16,229 / <span style="color:#1a9e2f">2,133</span> | 15,229 / <span style="color:#1a9e2f">3,133</span> | 7,685 / 10,677 | <span style="color:#1a9e2f">0.105</span> | <span style="color:#1a9e2f">10.05</span> |
| AttFuse | Baseline | 51 | 0.505 | 0.458 | 0.196 | – | 20,057 / 5,591 | 19,096 / 6,552 | 12,484 / 13,164 | – | – |
| AttFuse | Baseline + Laplace, last layer | 51 | 0.505 | 0.458 | 0.196 | ±0.0 | 20,057 / 5,586 | 19,100 / 6,543 | 12,478 / 13,165 | 0.118 | 26.01 |
| AttFuse | Baseline + Laplace, full network | 51 | 0.503 | 0.455 | 0.193 | −0.3 | 20,271 / 6,066 | 19,289 / 7,048 | 12,565 / 13,772 | 0.111 | 15.55 |
| AttFuse | VN-ES | 55 | 0.368 | 0.341 | 0.131 | −11.6 | 14,944 / <span style="color:#1a9e2f">4,610</span> | 14,397 / <span style="color:#1a9e2f">5,157</span> | 8,483 / <span style="color:#1a9e2f">11,071</span> | 0.097 | 13.21 |
| AttFuse | VN-β-NLL | 56 | <span style="color:#1a9e2f">0.534</span> | <span style="color:#1a9e2f">0.482</span> | <span style="color:#1a9e2f">0.200</span> | +2.4 | <span style="color:#1a9e2f">21,900</span> / 7,009 | <span style="color:#1a9e2f">20,795</span> / 8,114 | <span style="color:#1a9e2f">13,027</span> / 15,882 | <span style="color:#1a9e2f">0.091</span> | <span style="color:#1a9e2f">7.45</span> |
| AttFuse | MC-dropout p = 0.2 | 58 | 0.447 | 0.405 | 0.163 | −5.3 | 18,806 / 6,654 | 17,888 / 7,572 | 11,134 / 14,326 | 0.128 | 37.07 |
| AttFuse | MC-dropout p = 0.7 | 59 | 0.486 | 0.445 | 0.184 | −1.3 | 20,279 / 6,976 | 19,409 / 7,846 | 12,002 / 15,253 | 0.102 | 22.41 |
| CoBEVT | Baseline | 56 | 0.447 | 0.410 | <span style="color:#1a9e2f">0.164</span> | – | 16,417 / 2,931 | 15,718 / 3,630 | 9,586 / 9,762 | – | – |
| CoBEVT | Baseline + Laplace, last layer | 56 | 0.447 | 0.410 | <span style="color:#1a9e2f">0.164</span> | +0.1 | 16,421 / 2,932 | 15,730 / 3,623 | 9,586 / 9,767 | 0.147 | 54.22 |
| CoBEVT | Baseline + Laplace, full network | 56 | <span style="color:#1a9e2f">0.458</span> | <span style="color:#1a9e2f">0.418</span> | 0.162 | +0.9 | <span style="color:#1a9e2f">17,162</span> / 3,448 | <span style="color:#1a9e2f">16,394</span> / 4,216 | <span style="color:#1a9e2f">9,854</span> / 10,756 | 0.124 | 19.12 |
| CoBEVT | VN-ES | 60 | 0.438 | 0.398 | 0.157 | −1.2 | 16,171 / 2,972 | 15,409 / 3,734 | 9,258 / 9,885 | <span style="color:#1a9e2f">0.104</span> | 15.14 |
| CoBEVT | VN-β-NLL | 49 | 0.443 | 0.413 | 0.153 | +0.4 | 15,628 / <span style="color:#1a9e2f">2,045</span> | 15,093 / <span style="color:#1a9e2f">2,580</span> | 9,063 / <span style="color:#1a9e2f">8,610</span> | 0.107 | <span style="color:#1a9e2f">9.47</span> |
| CoBEVT | MC-dropout p = 0.2 | 46 | 0.406 | 0.365 | 0.126 | −4.5 | 15,802 / 4,118 | 15,030 / 4,890 | 8,150 / 11,770 | 0.160 | 60.66 |
| CoBEVT | MC-dropout p = 0.7 | 60 | 0.419 | 0.366 | 0.144 | −4.3 | 15,633 / 3,062 | 14,615 / 4,080 | 8,907 / 9,788 | <span style="color:#1a9e2f">0.104</span> | 13.13 |

<span style="color:#1a9e2f">Green</span> = best value **within each detector** for that metric (highest AP and TP; lowest FP, reg. ECE and NLL; ties at the shown precision are all green). ΔAP is not coloured.

### 9.2 Second real test set: UrbanIng-V2X (21 runs)

All 34 sequences, 6,800 frames, same checkpoints and threshold. **B** = without two-wheelers (main),
A = two-wheelers counted as vehicles. TP / FP are the same for A and B (same predictions).
<span style="color:#1a9e2f">Green</span> = best value **within each detector** for that metric (highest AP and TP; lowest FP, reg. ECE and NLL; ties at the shown precision are all green). ΔAP is not coloured.

| Detector | Method | AP@0.3 (B) ↑ | AP@0.5 (B) ↑ | AP@0.7 (B) ↑ | ΔAP@0.5 (B) | TP ↑ / FP ↓ @0.5 | Reg. ECE (B) ↓ | NLL (B) ↓ | AP@0.5 (A) ↑ | NLL (A) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| F-Cooper | Baseline | 0.373 | 0.332 | 0.140 | – | 114,586 / 17,382 | – | – | 0.313 | – |
| F-Cooper | Baseline + Laplace, last layer | 0.373 | 0.331 | 0.140 | ±0.0 | 114,551 / 17,425 | 0.165 | 60.66 | 0.313 | 84.51 |
| F-Cooper | Baseline + Laplace, full network | 0.378 | 0.334 | 0.139 | +0.3 | 116,760 / 19,359 | 0.144 | 27.22 | 0.316 | 45.76 |
| F-Cooper | VN-ES | <span style="color:#1a9e2f">0.392</span> | <span style="color:#1a9e2f">0.345</span> | <span style="color:#1a9e2f">0.160</span> | +1.3 | <span style="color:#1a9e2f">125,527</span> / 25,772 | <span style="color:#1a9e2f">0.099</span> | <span style="color:#1a9e2f">5.30</span> | <span style="color:#1a9e2f">0.326</span> | <span style="color:#1a9e2f">10.31</span> |
| F-Cooper | VN-β-NLL | 0.239 | 0.211 | 0.071 | −12.1 | 77,061 / 16,100 | 0.135 | 9.41 | 0.199 | 24.45 |
| F-Cooper | MC-dropout p = 0.2 | 0.276 | 0.248 | 0.115 | −8.3 | 86,944 / 13,406 | 0.174 | 44.64 | 0.234 | 69.40 |
| F-Cooper | MC-dropout p = 0.7 | 0.311 | 0.283 | 0.126 | −4.9 | 92,772 / <span style="color:#1a9e2f">7,646</span> | 0.114 | 14.76 | 0.267 | 26.47 |
| AttFuse | Baseline | 0.388 | 0.352 | 0.192 | – | 124,371 / 20,855 | – | – | 0.332 | – |
| AttFuse | Baseline + Laplace, last layer | 0.388 | 0.352 | 0.191 | ±0.0 | 124,331 / 20,866 | 0.159 | 31.95 | 0.332 | 43.49 |
| AttFuse | Baseline + Laplace, full network | 0.392 | 0.354 | 0.190 | +0.2 | 126,297 / 22,940 | 0.148 | 17.17 | 0.334 | 26.78 |
| AttFuse | VN-ES | 0.255 | 0.239 | 0.130 | −11.3 | 78,702 / <span style="color:#1a9e2f">8,064</span> | 0.139 | 14.12 | 0.225 | 19.20 |
| AttFuse | VN-β-NLL | <span style="color:#1a9e2f">0.422</span> | <span style="color:#1a9e2f">0.378</span> | <span style="color:#1a9e2f">0.195</span> | +2.6 | <span style="color:#1a9e2f">139,553</span> / 31,346 | <span style="color:#1a9e2f">0.120</span> | <span style="color:#1a9e2f">4.66</span> | <span style="color:#1a9e2f">0.357</span> | 13.37 |
| AttFuse | MC-dropout p = 0.2 | 0.273 | 0.256 | 0.149 | −9.6 | 84,738 / 10,172 | 0.172 | 24.92 | 0.242 | 35.94 |
| AttFuse | MC-dropout p = 0.7 | 0.385 | 0.350 | 0.180 | −0.2 | 122,606 / 21,237 | 0.121 | 6.19 | 0.331 | <span style="color:#1a9e2f">11.56</span> |
| CoBEVT | Baseline | 0.319 | 0.294 | <span style="color:#1a9e2f">0.168</span> | – | 98,276 / 10,781 | – | – | 0.277 | – |
| CoBEVT | Baseline + Laplace, last layer | 0.319 | 0.294 | 0.167 | ±0.0 | 98,308 / 10,773 | 0.184 | 87.97 | 0.278 | 115.96 |
| CoBEVT | Baseline + Laplace, full network | 0.328 | 0.300 | 0.167 | +0.6 | 102,083 / 13,343 | 0.155 | 24.79 | 0.283 | 43.72 |
| CoBEVT | VN-ES | <span style="color:#1a9e2f">0.335</span> | <span style="color:#1a9e2f">0.304</span> | 0.165 | +1.0 | <span style="color:#1a9e2f">102,502</span> / 11,246 | 0.123 | 8.51 | <span style="color:#1a9e2f">0.287</span> | 11.61 |
| CoBEVT | VN-β-NLL | 0.285 | 0.265 | 0.151 | −2.9 | 88,952 / <span style="color:#1a9e2f">9,428</span> | <span style="color:#1a9e2f">0.110</span> | <span style="color:#1a9e2f">5.59</span> | 0.251 | <span style="color:#1a9e2f">10.33</span> |
| CoBEVT | MC-dropout p = 0.2 | 0.291 | 0.264 | 0.126 | −3.0 | 92,905 / 15,584 | 0.203 | 66.85 | 0.249 | 94.25 |
| CoBEVT | MC-dropout p = 0.7 | 0.298 | 0.276 | 0.144 | −1.8 | 91,918 / 9,516 | 0.140 | 12.83 | 0.260 | 21.09 |
| V2X-ViT | Baseline (OpenCOOD recipe, ep31; no uncertainty runs yet) | 0.318 | 0.274 | 0.107 | – | 102,982 / 25,941 | – | – | 0.259 | – |

### 9.3 Sim-to-real checks and the fourth detector

**Thesis recipe vs default OpenCOOD recipe (V2V4Real test, AP@0.3 / 0.5 / 0.7):**

| Detector | Thesis recipe (60 epochs) | Default OpenCOOD recipe |
|---|---|---|
| F-Cooper | 0.521 / 0.462 / 0.158 (ep59) | 0.541 / 0.483 / 0.165 (ep15) |
| AttFuse | 0.505 / 0.458 / 0.196 (ep51) | 0.516 / 0.476 / 0.200 (ep15) |
| CoBEVT | 0.447 / 0.410 / 0.164 (ep56) | 0.040 / 0.034 / 0.013 (ep83) |

**LiDAR intensity is the main sim-to-real problem.** The default CoBEVT run collapses on V2V4Real (AP@0.5 0.034). When
the intensity is fixed to 0.95 at test time, the same kind of model reaches 0.480 (default ep55). The thesis F-Cooper and
AttFuse models also depend on intensity.

**All diagnostic results (V2V4Real test unless noted, score threshold 0.2, AP@0.3 / 0.5 / 0.7).** These are test-time
checks only; none of them changes a thesis table. Their eval folders (`eval_diag_cobevt_default/`,
`eval_diag_cobevt_settings/`, `eval_opv2v_test/`, `eval_paper_ckpts/`) were deleted on 2026-12-04; the numbers are kept here.

*LiDAR intensity fixed to 0.95 at test time* (OPV2V median intensity 0.97, V2V4Real 0.06):

| Model | Normal | Intensity 0.95 |
|---|---|---|
| F-Cooper, thesis recipe, ep59 | 0.521 / 0.462 / 0.158 | 0.557 / 0.499 / 0.253 |
| AttFuse, thesis recipe, ep51 | 0.505 / 0.458 / 0.196 | 0.565 / 0.527 / 0.276 |
| CoBEVT, thesis recipe, ep56 | 0.447 / 0.410 / 0.164 | 0.561 / 0.528 / 0.285 |
| F-Cooper, default OpenCOOD, ep15 | 0.541 / 0.483 / 0.165 | 0.530 / 0.480 / 0.206 |
| AttFuse, default OpenCOOD, ep15 | 0.516 / 0.476 / 0.200 | 0.517 / 0.484 / 0.247 |
| CoBEVT, default OpenCOOD, ep83 | 0.040 / 0.034 / 0.013 | 0.549 / 0.506 / 0.257 |
| CoBEVT, default OpenCOOD, ep55 | 0.080 / 0.067 / 0.015 | 0.526 / 0.480 / 0.232 |

*CoBEVT checkpoints and settings:*

| Run / change | AP@0.3 / 0.5 / 0.7 |
|---|---|
| Default OpenCOOD CoBEVT, ep10 / ep30 / ep50 / ep60 / ep70 / ep83 (AP@0.5) | 0.219 / 0.024 / 0.068 / 0.018 / 0.047 / 0.034 |
| Default ep83, LiDAR z shifted by +0.3 m | 0.052 / 0.045 / 0.015 |
| Default ep83, `max_num` 300 instead of 100 | 0.040 / 0.034 / 0.013 (no effect; GT padding only) |
| Default ep83, without the fusion mask | 0.042 / 0.032 / 0.011 |
| Thesis CoBEVT, ep10 / ep30 (AP@0.5) | 0.311 / 0.368 (steady, no collapse) |
| Thesis CoBEVT ep56 with the fusion mask | 0.441 / 0.397 / 0.149 |
| Thesis CoBEVT ep56, `max_num` 100 instead of 300 | 0.447 / 0.409 / 0.164 |

So the default CoBEVT collapse is not caused by the checkpoint choice, z range, `max_num` or the fusion mask (each
≤ 1.3 AP points); fixing the intensity removes it.

*Same models on OPV2V test (simulation) and the authors' V2V4Real-trained checkpoints:*

| Detector | Default OpenCOOD, OPV2V test | Authors' V2V4Real Table 3 checkpoint, V2V4Real test |
|---|---|---|
| F-Cooper | 0.894 / 0.884 / 0.806 (ep15) | 0.683 / 0.607 / 0.318 |
| AttFuse | 0.875 / 0.867 / 0.787 (ep15) | 0.715 / 0.647 / 0.336 |
| CoBEVT | 0.932 / 0.920 / 0.850 (ep83) | 0.731 / 0.665 / 0.360 |

The authors' checkpoints reproduce the V2V4Real paper's Table 3 exactly with our inference code (AP@0.5 / 0.7:
60.7 / 31.8, 64.7 / 33.6, 66.5 / 36.0), so our evaluation is correct. Default CoBEVT is fine on OPV2V (0.920) and fails
only on real data.

**V2X-ViT (fourth detector; `ocd_recipe` is the baseline):**

| Run | AP@0.3 | AP@0.5 | AP@0.7 | TP / FP @0.5 |
|---|---|---|---|---|
| Thesis recipe, ep54 | 0.122 | 0.110 | 0.053 | 5,348 / 3,637 |
| Thesis recipe, ep54, intensity fixed to 0.95 | 0.533 | 0.495 | 0.270 | – |
| OpenCOOD-repo recipe, ep31 | 0.357 | 0.313 | 0.091 | 13,649 / 5,506 |
| OpenCOOD-repo recipe, ep31, intensity fixed to 0.95 | 0.411 | 0.366 | 0.186 | – |
| OpenCOOD-repo recipe retrained in this repo (`ocd_recipe`), ep31 | 0.382 | 0.352 | 0.100 | 14,435 / 4,612 |

The model and inference code are the same in all V2X-ViT runs; the gap comes from training-recipe differences.
Only the `ocd_recipe` run is kept. The thesis-recipe run (ep54), the OpenCOOD-repo run (ep31, trained in the separate
OpenCOOD repo) and the intensity tests were deleted on 2026-12-04 (configs, run folders, eval folders); only the numbers
in the table above are kept.

**V2X-ViT uncertainty runs (all on `ocd_recipe`, status 2026-12-05):**

| Method | Config / input | Status |
|---|---|---|
| MC-dropout p = 0.2 | `v2xvit/point_pillar_v2xvit_ocd_recipe_MC.yaml` | training on GPU 0 since 2026-12-04 15:22 UTC (60 epochs); epoch 22 on 2026-12-05 |
| Laplace, last layer + full network | baseline ckpt 31 (`results/scripts/v2xvit_ocd_recipe_laplace.sh`, 20 JVP samples like CoBEVT) | last layer done (V2V4Real + UrbanIng-V2X); full network: curvature done, V2V4Real test running on GPU 1 since 2026-12-05 06:49 UTC, UrbanIng-V2X test after it |
| VN-ES | `v2xvit/point_pillar_v2xvit_ocd_recipe_VN_ES.yaml` | queued: first GPU that frees up (`results/scripts/v2xvit_ocd_recipe_VN_train.sh`) |
| VN-β-NLL | `v2xvit/point_pillar_v2xvit_ocd_recipe_VN_NLL.yaml` | queued: second GPU that frees up |
The `ocd_recipe` retrain (run `saved_logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03`, config
`v2xvit/point_pillar_v2xvit_ocd_recipe.yaml`) finished on 2026-12-02. Its OPV2V val. detection loss is lowest at ep31 (0.255)
and rises to 0.452 at ep60, almost all in the class part (0.143 → 0.338; box part flat at 0.11). Selection:
`results/checkpoint_selection/v2xvit_ocd_recipe_val_loss.csv`. It confirms that the training recipe, not the code, causes
the low thesis-recipe score (0.110 → 0.352 AP@0.5).

**Why checkpoint 31 for V2X-ViT `ocd_recipe`.** It follows the fixed thesis rule (section 7.2): lowest OPV2V validation
detection loss within epochs 31–60. Checkpoint 31 is the lowest in that window, but only because it is the first epoch the
rule looks at. The loss rises almost every epoch after it (0.255 → 0.340 at ckpt 50 → 0.452 at ckpt 60). The validation
losses in the training log (log epoch N−1 = checkpoint N) show that the minimum of the **whole run** is earlier:

| Checkpoint | 11 | 16 | 17 | 18–21 | 25 | 31 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|
| OPV2V val. loss | 0.265 | 0.228 | **0.227** | 0.228–0.229 | 0.243 | 0.255 | 0.340 | 0.452 |

- This recipe drops the learning rate ×0.1 at epochs 15 and 50. The loss reaches its minimum just after the first drop
  (checkpoint 17). After that the model overfits OPV2V. The class loss rises (0.143 at ckpt 31 → 0.338 at ckpt 60); the
  box loss stays flat at about 0.11.
- The window 31–60 was set for the thesis-recipe runs, whose loss is lowest late in training (F-Cooper ckpt 59,
  AttFuse 51, CoBEVT 56). It is kept the same for every run so all checkpoints are chosen the same way. For this recipe
  it cuts off the true minimum.
- Epochs 50–60 are **not** a better choice here: they have the highest validation loss of the run.
- The checkpoint is chosen on OPV2V validation only. Picking it by V2V4Real AP would tune on the test set.
- Checkpoint 17 has not been tested on V2V4Real or UrbanIng-V2X. If it is, report it only as a side note, not in the
  main table.

**CoBEVT with the OpenCOOD-repo recipe (`ocd_recipe`, ablation; not used).** CoBEVT was also retrained in this
repo with the OpenCOOD-repo recipe (OpenCOOD `point_pillar_cobevt.yaml`: batch 4, cosine LR with warm-up, 90 epochs, plus
the same switches as V2X-ViT `ocd_recipe`: no augmentation, `shuffle_cav: false`, `neg_all_non_pos`, `gt_min_corners: 8`).
Finished 2026-12-04. Selection over epochs 31–90: lowest OPV2V val. detection
loss at ckpt 32 (0.245; ckpt 33 0.247, ckpt 42 0.251), then it rises to 0.321 at ckpt 60 and 0.729 at ckpt 90, almost all
in the class part (0.128 → 0.629; box part flat at 0.10–0.13), the same overfitting pattern as V2X-ViT `ocd_recipe`.

| CoBEVT run | V2V4Real AP@0.3 / 0.5 / 0.7 | V2V4Real TP / FP @0.5 | UrbanIng B AP@0.3 / 0.5 / 0.7 | UrbanIng TP / FP @0.5 | UrbanIng A AP@0.5 |
|---|---|---|---|---|---|
| Thesis recipe, ep56 (baseline) | 0.447 / 0.410 / 0.164 | 15,718 / 3,630 | 0.319 / 0.294 / 0.168 | 98,276 / 10,781 | 0.277 |
| OpenCOOD-repo recipe retrained in this repo (`ocd_recipe`), ep32 | 0.332 / 0.308 / 0.115 | 12,453 / 3,782 | 0.273 / 0.242 / 0.111 | 86,683 / 16,257 | 0.229 |

Unlike V2X-ViT, CoBEVT gets **worse** with the OpenCOOD-repo recipe (−10.2 AP@0.5 on V2V4Real, −5.2 on UrbanIng B), with
fewer TPs and more FPs on both sets. So the thesis recipe stays the CoBEVT baseline and all CoBEVT uncertainty runs keep
it; `ocd_recipe` is only a recipe ablation. Its config, run folder, checkpoints, scripts and eval folders were
deleted on 2026-12-04; only the numbers above are kept. (UrbanIng was run with `max_num: 300`, as for V2X-ViT.)

### 9.4 Asynchronous (time-delayed) training — in progress

**Question.** Real V2V communication is not instant: when the ego car fuses a message, the other car's LiDAR scan is
already older. Does training with that delay make a detector more robust to it, and what does it cost when there is
no delay?

**How the delay works** (`opencood/data_utils/datasets/basedataset.py`, `time_delay_calculation`):
- The ego car's own scan is always the current frame.
- With `async: true` and `async_mode: 'sim'`, every **other** car's LiDAR scan and pose are taken from
  `async_overhead` = 100 ms earlier, i.e. **1 frame at 10 Hz** (the delay in ms is divided by 100 to get frames).
- That older scan is projected into the ego car's **current** pose. Static objects stay aligned; moving vehicles in
  the other car's scan are shifted by about one frame of motion, so the fused features are slightly misaligned.
- The other mode, `async_mode: 'real'`, draws a random delay (here 49–149 ms → 0 or 1 frame). It is not used.
- Checked on real data samples: the other car gets `time_delay = 1` with async on and `0` with it off, on OPV2V train
  and on the V2V4Real test set.
- F-Cooper and AttFuse do not read the time-delay value itself; they only see the delayed features.

**Runs:**

| Detector | Config | Status | Run folder |
|---|---|---|---|
| F-Cooper | `async/point_pillar_fcooper_async.yaml` | done (60 epochs, best ckpt ep59), tested 2026-12-03 | `saved_logs/point_pillar_fcooper_async_2026_12_01_11_24_07` |
| AttFuse | `async/point_pillar_intermediate_fusion_async.yaml` | training finished 2026-12-04 (GPU 1, 60 epochs); checkpoint selection and V2V4Real tests running (`results/scripts/attfuse_async_after_train.sh`) | `saved_logs/point_pillar_attfuse_async_2026_12_03_04_51_59` |
| CoBEVT | – | not part of the experiment | – |

**Test plan** (same rules as every thesis run: checkpoint with the lowest OPV2V validation detection loss over
epochs 31–60, V2V4Real test, score threshold 0.2). Every async model is tested **with the delay on and off**, and the
normal baseline is also tested with the delay on, so each number has a fair partner:

| Model | Delay at test | Answers |
|---|---|---|
| Baseline | off | reference (thesis result, table 9.1) |
| Baseline | on | how much does a normal model lose under delay? |
| Async model | off | does async training cost accuracy without delay? |
| Async model | on | does async training recover the loss under delay? |

This runs automatically after training (`results/scripts/fcooper_async_after_train.sh` and
`results/scripts/attfuse_async_after_train.sh`, GPU 1).
Results land in `opencood/logs/eval_async_v2v4real/`, with a summary table in its `README.md`.

**Results, V2V4Real test (F-Cooper):**

| Model | Delay at test | AP@0.3 | AP@0.5 | AP@0.7 | TP / FP @0.5 |
|---|---|---|---|---|---|
| Baseline (ep59) | off | 0.521 | 0.462 | 0.158 | 18,966 / 6,123 |
| Baseline (ep59) | on (100 ms) | 0.501 | 0.418 | 0.132 | 18,034 / 7,040 |
| Async (ep59) | off | 0.307 | 0.273 | 0.124 | 11,258 / 3,695 |
| Async (ep59) | on (100 ms) | 0.289 | 0.241 | 0.112 | 10,526 / 4,293 |

The 100 ms delay costs the normal F-Cooper 4.4 AP@0.5 points (0.462 → 0.418). The async-trained F-Cooper is much worse
in both cases (0.273 without delay, 0.241 with it): it finds ~40 % fewer true positives. So for F-Cooper, async training
does not recover the delay loss, and it costs a lot of accuracy.

**Results, V2V4Real test (AttFuse):**

| Model | Delay at test | AP@0.3 | AP@0.5 | AP@0.7 | TP / FP @0.5 |
|---|---|---|---|---|---|
| Baseline (ep51) | off | 0.505 | 0.458 | 0.196 | 19,096 / 6,552 |
| Baseline (ep51) | on (100 ms) | 0.488 | 0.423 | 0.178 | 18,352 / 7,281 |
| Async | off | ⏳ | ⏳ | ⏳ | ⏳ |
| Async | on (100 ms) | ⏳ | ⏳ | ⏳ | ⏳ |

The 100 ms delay costs the normal AttFuse 3.5 AP@0.5 points (0.458 → 0.423), a bit less than F-Cooper (4.4).

⏳ = pending: AttFuse async training finished 2026-12-04 19:48 UTC; checkpoint selection (epochs 31–60) and the
two async tests are running.

---

## 10. Main findings

1. **Baseline + full-network Laplace is the safe default.** It does not retrain the detector: it only needs a post-hoc
   fitting step on the training data (one pass, the weights stay the same). It keeps detection accuracy
   (ΔAP@0.5 −0.8 to +0.9 on V2V4Real, +0.2 to +0.6 on UrbanIng). On V2V4Real it gives reg. ECE 0.111–0.125 and
   NLL 15.5–22.4 on all three detectors.
2. **Full network beats last layer** for Laplace on every detector and both datasets
   (V2V4Real NLL 59.0 → 22.4, 26.0 → 15.5, 54.2 → 19.1). Last-layer Laplace hardly changes the boxes and calibrates worst.
3. **VN-β-NLL is the best retrained method where it keeps AP.** AttFuse VN-β-NLL is the best run overall on both datasets
   (V2V4Real AP@0.5 0.482, reg. ECE 0.091, NLL 7.45). On CoBEVT it has the lowest NLL among the V2V4Real runs that keep AP
   (9.47). On F-Cooper it loses 12 AP points on both datasets.
4. **VN-ES and MC-dropout usually cost detection.** On V2V4Real they lose 1.2 to 11.6 AP@0.5 points. VN-ES is the
   exception on UrbanIng (+1.3 F-Cooper, +1.0 CoBEVT).
5. **A higher dropout rate calibrates much better.** MC p = 0.7 vs p = 0.2 on V2V4Real: NLL 30.8 → 10.1, 37.1 → 22.4,
   60.7 → 13.1, with less AP loss on F-Cooper and AttFuse.
6. **Box tightness suffers most from sim-to-real.** Baseline AP@0.7 is only 34–43% of AP@0.5, and about half of the
   detections at IoU 0.7 are false positives.
7. **UrbanIng-V2X tells a similar story.** CoBEVT is the weakest baseline on both datasets; F-Cooper and AttFuse swap places
   (V2V4Real 0.462 vs 0.458, almost tied; UrbanIng 0.332 vs 0.352). AP@0.5 is 0.11–0.13 lower, and
   precision is higher, so the gap comes from missed vehicles. Calibration is a bit worse than on V2V4Real. Counting
   two-wheelers (A) raises NLL 1.3–2.9×.
8. **Cost:** Laplace adds a fitting step on the training data (one pass) instead of 60 training epochs, but it is slower
   at test time. Full-network Laplace takes about 4–7 s per frame. In total (fit + test) on one A100, last layer takes
   about 1.5 h and full network about 10–12 h, mostly the test pass.

---

## 11. Where the results come from

| Result | Files |
|---|---|
| V2V4Real, 21 runs (table 9.1) | `opencood/logs/eval_metrics5/<det>_<method>/eval.yaml` (`base`, `lap_ll`, `lap_full`, `vn_es`, `bnll`, `mc02`, `mc07`) |
| V2V4Real, one folder per run with checkpoint symlink | `opencood/logs/eval_final_v2v4real/` (AP@0.3/0.5 from the first evaluation; ECE / NLL / AP@0.7 come from `eval_metrics5/`) |
| Laplace fits and first evaluations | `/data/s2/aziya_master/saved_logs/*_laplace_{ggn,full}/` |
| UrbanIng-V2X (table 9.2) | `opencood/logs/eval_final_urbaning_v2x/<run>/eval.yaml` (B) and `eval_with_2w.yaml` (A); summary in its `README.md` |
| Default OpenCOOD and V2X-ViT runs | `opencood/logs/eval_final_v2v4real/*_opv2v_default_*`, `v2xvit_ocd_recipe_best_ep31` |
| Intensity and settings diagnostics, OPV2V test, authors' checkpoints | folders deleted 2026-12-04; all numbers in section 9.3 |
| Async experiment (section 9.4) | configs `opencood/hypes_yaml/async/`; tests `opencood/logs/eval_async_v2v4real/` (summary `README.md`); checkpoint selection `results/checkpoint_selection/fcooper_async_val_loss.csv` |
| Training runs and checkpoints | `/data/s2/aziya_master/saved_logs/` and `opencood/logs/` (section 8) |

Note: `results/` is tracked by git (removed from `.gitignore` on 2026-12-03).
