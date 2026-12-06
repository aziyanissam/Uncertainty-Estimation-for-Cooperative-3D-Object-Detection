# Uncertainty Estimation for Cooperative 3D Object Detection 

This repository adds **uncertainty estimation** to cooperative (vehicle-to-vehicle) 3D object
detectors. The detectors are trained on the **OPV2V** simulation dataset and tested on two real-world datasets:
**V2V4Real** and, as a second test set, **UrbanIng-V2X** (inference only).

The code is built on the official [V2V4Real](https://github.com/ucla-mobility/V2V4Real) codebase, which is built on
[OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD). All original features still work. See the
[original README](https://github.com/ucla-mobility/V2V4Real#readme) for them.

<p align="center">
<img src="imgs/scene1.png" width="600" alt="V2V4Real scene">
</p>

## What this repo adds

A detector normally gives a box and a confidence score. It does not say **how sure it is about the box position and size**.
This repo adds that: every predicted box also gets a **variance** (an "error bar") for x, y, z, height, width, length and yaw.

**Detectors** (all with a PointPillars backbone, intermediate fusion):

| Detector | Paper | Configs |
|---|---|---|
| F-Cooper | [SEC 2019](https://arxiv.org/abs/1909.06459) | `opencood/hypes_yaml/fcooper/` |
| AttFuse (Attentive Fusion) | [ICRA 2022](https://arxiv.org/abs/2109.07644) | `opencood/hypes_yaml/attfuse/` |
| CoBEVT | [CoRL 2022](https://arxiv.org/abs/2207.02202) | `opencood/hypes_yaml/cobevt/` |
| V2X-ViT (OpenCOOD-repo recipe) | [ECCV 2022](https://arxiv.org/abs/2203.10638) | `opencood/hypes_yaml/v2xvit/` |

**Uncertainty methods:**

| Method | Idea in one line | Needs training? |
|---|---|---|
| **Laplace approximation** (last layer or full network) | Fits a Gaussian around the trained weights and turns it into a variance per box. | No retraining: a post-hoc fitting step on the training data (one pass, weights not changed) |
| **Variance network, β-NLL** | The network has an extra head that predicts the variance; trained with the β-NLL loss. | Yes |
| **Variance network, Energy Score (ES)** | Same extra head, trained with the Energy Score loss. | Yes |
| **MC-dropout** | Dropout stays on at test time; the spread over 20 forward passes is the uncertainty. | Yes (model with dropout) |

## Setup

Same as the original V2V4Real codebase:

```shell
conda create -n v2v4real python=3.7
conda activate v2v4real
conda install pytorch==1.12.0 torchvision==0.13.0 cudatoolkit=11.3 -c pytorch -c conda-forge
pip install spconv-cu113
pip install -r requirements.txt
python setup.py develop
python opencood/utils/setup.py build_ext --inplace
```

## Data

Download both datasets (OPV2V format):
- OPV2V: https://mobility-lab.seas.ucla.edu/opv2v/ (used for training)
- V2V4Real: https://research.seas.ucla.edu/mobility-lab/v2v4real/ (used for testing)
- UrbanIng-V2X: https://arxiv.org/abs/2510.23478 (second real test set, all 34 sequences; only the two vehicles' LiDARs are used)

```
opv2v_data/       train/  validate/  test/
v2v4real_data/    train/  validate/  test/
urbaning_v2x/opencood/   test_with_2w/  test_no_2w/
```

### Dataset splits

| Dataset | Split | Use | Size (ego frames) |
|---|---|---|---|
| OPV2V (simulation, CARLA) | train | training of all models; Laplace curvature; observation noise | 44 scenes, 6,765 frames |
| OPV2V | validate | checkpoint selection only (lowest detection val. loss, epochs 31–60) | 9 scenes, 1,980 frames |
| OPV2V | test | not used for thesis numbers | 20 scenes, 2,720 frames |
| V2V4Real (real) | train / validate | **not used** (sim-to-real: no training on real data) | 32 scenes, 7,105 frames / 3 scenes, 748 frames |
| V2V4Real | test | **real test set 1** | 9 scenes, 1,993 frames (3,986 scans) |
| UrbanIng-V2X (real) | all 34 sequences | **real test set 2**: the paper's train/val/test splits are not used, since nothing is trained on it | 34 sequences (intersection 1/2/3: 17/10/7), 6,800 frames |

### Class selection

All models detect **one class, "vehicle"**. The loader (`opencood/utils/box_utils.py`) drops only `Pedestrian` boxes. Every other
labelled type becomes a "vehicle" ground-truth box.

| Dataset | Ground truth ("vehicle") | Not ground truth |
|---|---|---|
| OPV2V | every labelled CARLA vehicle (the labels have no object type) | — |
| V2V4Real test | Car 20,113, Truck 1,207, Van 436, Bus 256, ConcreteTruck 108, BicycleRider 1, Scooter 1 | Pedestrian (284) |
| UrbanIng-V2X **B** (`test_no_2w`), **main** | Car, Van, Truck, Bus, Trailer, OtherVehicle (the paper's "Vehicle" + "Heavy Vehicle") | Pedestrian, OtherPedestrians, Animal, Other + the two-wheelers |
| UrbanIng-V2X A (`test_with_2w`), extra | as B **+ Cyclist, Motorcycle, EScooter** (18,033 boxes, 5.4% of A; same code rule as V2V4Real) | Pedestrian, OtherPedestrians, Animal, Other |

UrbanIng-V2X label counts (ego vehicle, all frames): Car 272,437; Van 22,898; Cyclist 15,318; Truck 11,003; Bus 5,581;
Trailer 5,062; EScooter 2,177; Motorcycle 538; OtherVehicle 510. The same predictions are scored against A and B in one pass.

**B is the main UrbanIng-V2X number.** OPV2V has no two-wheelers (narrowest box 1.79 m) and the V2V4Real paper labels only 5 vehicle
types (its test set has 2 two-wheeler boxes on disk). The OPV2V-trained models detect none of the UrbanIng-V2X two-wheelers
(0 of ≈ 3,770 at IoU ≥ 0.3), so A only adds guaranteed misses. Details: `results/thesis_work_overview.md` (section 3.2).

### UrbanIng-V2X conversion

UrbanIng-V2X is converted to the V2V4Real format:
- **LiDAR:** only the LiDARs of the two vehicles are used (no infrastructure). Intensity is scaled from 0–255 to 0–1.
- **Boxes:** moved from world coordinates into each vehicle's LiDAR frame.
- **Conversion scripts:** `opencood/urbaning_v2x/` (download, unpack, `convert_lidar_only.py`,
  `make_v2v4real_style_labels.py`; they need the official `urbaning` devkit env). Steps: `opencood/urbaning_v2x/README.md`;
  notes: `results/thesis_work_overview.md` (section 3.3).

**Before training, change the paths at the top of each config** (`root_dir`, `validate_dir`) to your own data folders.

## How to use

Run all commands from the repository root. Choose the GPU with `CUDA_VISIBLE_DEVICES`.

### 1. Train

```shell
# Baseline detector (no uncertainty)
python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/fcooper/point_pillar_fcooper.yaml

# Variance network with β-NLL
python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/fcooper/point_pillar_fcooper_VN_NLL.yaml

# Variance network with Energy Score
python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/fcooper/point_pillar_fcooper_VN_ES.yaml

# MC-dropout model
python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/fcooper/point_pillar_fcooper_MC.yaml
```

The AttFuse and CoBEVT configs work the same way (`attfuse/...`, `cobevt/...`). Checkpoints are saved in `opencood/logs/<name>_<date>/`.

Async (time-delayed) training, see [Asynchronous training](#asynchronous-time-delayed-training-in-progress):

```shell
python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/async/point_pillar_fcooper_async.yaml
python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/async/point_pillar_intermediate_fusion_async.yaml
```
Every uncertainty config uses **the same training settings as its own baseline**; only the model head and the loss change.

### 2. Pick a checkpoint

Training saves 60 checkpoints. I pick the one with the **lowest OPV2V validation loss** from epochs 31–60. For variance
networks, only the detection part of the loss (classification + box regression) is used, so the choice is comparable to the baseline.

```shell
python opencood/tools/det_val_loss.py opencood/logs/<run_folder> 31 60 val_loss.csv
```

It writes one row per checkpoint. Use the `det_loss` column and take the epoch with the lowest value.

### 3. Prepare a test folder

Make a folder with the chosen checkpoint and a copy of its `config.yaml`. In that copy, set:

```yaml
dataset: v2v4real
validate_dir: /path/to/v2v4real_data/test
```

All evaluations use `score_threshold: 0.2` (in `postprocess`). This matters, because the AP code does not sort boxes by score
across frames.

### 4. Test on V2V4Real

```shell
# Baseline: detection AP only
python opencood/tools/inference.py --model_dir <test_folder> --fusion_method intermediate

# Variance network (β-NLL or ES)
python opencood/tools/inference_vn.py --model_dir <test_folder> --fusion_method intermediate

# MC-dropout (20 forward passes)
python opencood/tools/inference_mc.py --model_dir <test_folder> --fusion_method intermediate --mc_passes 20
```

### Test on UrbanIng-V2X (both label sets in one pass)

Use the same test folder with `validate_dir` set to `.../urbaning_v2x/opencood/test_with_2w`. Then add
`--extra_gt_dir` to any of the four inference scripts:

```shell
python opencood/tools/inference.py --model_dir <test_folder> --fusion_method intermediate \
    --extra_gt_dir /path/to/urbaning_v2x/opencood/test_no_2w
```

The model runs once per frame, and its boxes are scored against both label sets:
- `test_no_2w` results (**B, main**): `extra_gt_test_no_2w/eval.yaml`
- `test_with_2w` results (A, extra): `eval.yaml`

Code: `opencood/tools/extra_gt.py`. Without the flag nothing changes.

### 5. Laplace (after training, on the baseline model)

Two steps: compute the curvature on the OPV2V training set, then test on V2V4Real.

```shell
# Last layer (detection heads only)
python opencood/uncertainty_laplace/compute_laplace.py   --model_dir <test_folder> --laplace_dir <laplace_out> --param_scope heads
python opencood/uncertainty_laplace/inference_laplace.py --model_dir <test_folder> --laplace_dir <laplace_out> --param_scope heads

# Full network
python opencood/uncertainty_laplace/compute_laplace.py   --model_dir <test_folder> --laplace_dir <laplace_out> --param_scope full
python opencood/uncertainty_laplace/inference_laplace.py --model_dir <test_folder> --laplace_dir <laplace_out> --param_scope full
```

Good to know:
- `compute_laplace.py` switches the dataset back to OPV2V by itself, so the same test folder works for both steps.
- The curvature is the **GGN** (generalized Gauss-Newton) for the last layer and a **sampled Fisher** for the full network.
- The prior precision is chosen automatically (`--prior_precision auto`, by marginal likelihood).
- Time on one A100: last layer about 1.5 h, full network about 10–12 h (mostly the test pass).

### 6. Outputs

Each test run writes `eval.yaml` into its folder (and prints the same numbers):
- `ap_30`, `ap_50`, `ap_70`: AP at IoU 0.3, 0.5 and 0.7
- `tp_30`, `fp_30`, `tp_50`, `fp_50`, `tp_70`, `fp_70`: true and false positives at each IoU
- `regression_ece`, `nll`: regression ECE and Gaussian NLL of the box regression (uncertainty methods only)

### 7. Plots

Bird's-eye-view figures: `opencood/tools/visualize_scene_uncertainty.py` (whole scene, boxes coloured by uncertainty) and
`opencood/tools/visualize_object_uncertainty.py` (uncertainty contours around single objects).

LiDAR figures of one OPV2V frame:
- **Thesis figure:** ego scan alone vs all vehicles merged, as PDF + PNG.
  `python results/scripts/make_lidar_thesis_figure.py <scenario_dir> <frame> <out_prefix>`
- **Bird's-eye PNG + JSON data for an interactive 3D viewer:**
  `python results/scripts/make_opv2v_lidar_viz.py <scenario_dir> <frame> <out_dir> [max_points_per_cav]`

## Metrics in short

| Metric | Question it answers | Better |
|---|---|---|
| AP@0.3 / 0.5 / 0.7 | Are the boxes correct? | higher |
| TP / FP | How many boxes match a real object, and how many don't? | more TP, fewer FP |
| Regression ECE | Are the box error bars the right size? | lower |
| NLL | How likely are the true boxes under the predicted distribution? (accuracy and uncertainty together) | lower |

Regression ECE and NLL are computed on the positive anchors in the encoded regression space
(x, y, z, h, w, l, sin of the yaw error), assuming a Gaussian for each dimension.
NLL is summed over the 7 dimensions and averaged per box.

## Main results (train OPV2V → test V2V4Real)

Best checkpoint of each run, score threshold 0.2, V2V4Real test (1,993 frames). TP / FP at IoU 0.5.
All 21 runs and the TP / FP at IoU 0.3 and 0.7: `results/thesis_work_overview.md` (section 9.1).

| Detector | Method | AP@0.3 ↑ | AP@0.5 ↑ | AP@0.7 ↑ | TP / FP @0.5 | Reg. ECE ↓ | NLL ↓ |
|---|---|---|---|---|---|---|---|
| F-Cooper | Baseline | 0.521 | 0.462 | 0.158 | 18,966 / 6,123 | – | – |
| F-Cooper | Baseline + Laplace full network | 0.514 | 0.454 | 0.153 | 19,235 / 7,010 | 0.125 | 22.4 |
| F-Cooper | MC-dropout p = 0.7 | 0.462 | 0.407 | 0.110 | 15,229 / 3,133 | 0.105 | 10.1 |
| F-Cooper | VN-β-NLL | 0.379 | 0.342 | 0.152 | 14,277 / 4,919 | 0.113 | 10.4 |
| AttFuse | Baseline | 0.505 | 0.458 | 0.196 | 19,096 / 6,552 | – | – |
| AttFuse | Baseline + Laplace full network | 0.503 | 0.455 | 0.193 | 19,289 / 7,048 | 0.111 | 15.5 |
| AttFuse | VN-β-NLL | 0.534 | 0.482 | 0.200 | 20,795 / 8,114 | 0.091 | 7.45 |
| CoBEVT | Baseline | 0.447 | 0.410 | 0.164 | 15,718 / 3,630 | – | – |
| CoBEVT | Baseline + Laplace full network | 0.458 | 0.418 | 0.162 | 16,394 / 4,216 | 0.124 | 19.1 |
| CoBEVT | VN-β-NLL | 0.443 | 0.413 | 0.153 | 15,093 / 2,580 | 0.107 | 9.47 |
| CoBEVT | MC-dropout p = 0.7 | 0.419 | 0.366 | 0.144 | 14,615 / 4,080 | 0.104 | 13.1 |

Main findings:
- **Baseline + full-network Laplace** is the safe default. It needs no retraining (only a post-hoc fitting step on the
  training data), keeps the detection accuracy
  (−0.8 to +0.9 AP@0.5) and gives reg. ECE 0.111–0.125 and NLL 15.5–22.4 on all three detectors.
- **VN-β-NLL is the best retrained method where it keeps the AP:** on AttFuse it has the best reg. ECE and NLL of all runs
  (0.091 / 7.45) and +2.4 AP@0.5; on CoBEVT the lowest NLL (9.47) at +0.4 AP@0.5. On F-Cooper β-NLL lost 12 AP@0.5 points
  (4,689 fewer true positives at IoU 0.5); there MC-dropout p = 0.7 calibrates best (0.105 / 10.1) but costs 5.5 points.
- **Full network beats the last layer** for Laplace on every detector: reg. ECE 0.143 → 0.125, 0.118 → 0.111, 0.147 → 0.124 and
  NLL 59.0 → 22.4, 26.0 → 15.5, 54.2 → 19.1 — the same trend as Yun & Liu (CoRL 2022, Table 2).
- **VN-ES and MC-dropout cost detection** (−1.2 to −11.6 AP@0.5 against each detector's own baseline). A higher dropout rate
  (p = 0.7) calibrates much better than p = 0.2 (NLL 30.8 → 10.1, 37.1 → 22.4, 60.7 → 13.1).
- **Box tightness suffers most in the sim-to-real transfer:** AP@0.7 is only 34–43% of AP@0.5 for the baselines, and about
  half of the detections at IoU 0.7 are false positives.

**V2X-ViT (4th detector, OpenCOOD-repo recipe):**
- Trained in this repo with the OpenCOOD-repo recipe (`v2xvit/point_pillar_v2xvit_ocd_recipe.yaml`, finished 2026-12-02).
  Best checkpoint epoch 31 (same selection rule as the other detectors): AP@0.3 / 0.5 / 0.7 = 0.382 / 0.352 / 0.100,
  TP / FP @0.5 = 14,435 / 4,612.
- Uncertainty runs on this recipe: MC-dropout p = 0.2 (`v2xvit/point_pillar_v2xvit_ocd_recipe_MC.yaml`, training since
  2026-12-04, epoch 22 of 60 on 2026-12-05), Laplace last layer (done) and full network (curvature done, tests running) on
  the ep31 checkpoint, and VN-ES / VN-β-NLL (queued until a GPU frees up).
- With the thesis recipe V2X-ViT reached only 0.110 AP@0.5, so the recipe, not the model code, made the difference.
- Details: `results/thesis_work_overview.md` (section 9.3).

## Second real test set: UrbanIng-V2X (baselines)

All 34 sequences (6,800 frames, 2 vehicles each), same checkpoints, score threshold 0.2.
- **B = without two-wheelers (main)**, A = two-wheelers counted as vehicle (extra; no model detects them).
- TP / FP are the same in A and B (same predictions); only the number of GT boxes differs.
- Full tables: `results/thesis_work_overview.md` (section 9.2).

| Detector | AP@0.3 / 0.5 / 0.7 (B) | AP@0.3 / 0.5 / 0.7 (A) | TP / FP @0.5 | V2V4Real AP@0.5 |
|---|---|---|---|---|
| F-Cooper | 0.373 / 0.332 / 0.140 | 0.352 / 0.313 / 0.132 | 114,586 / 17,382 | 0.462 |
| AttFuse | 0.388 / 0.352 / 0.192 | 0.367 / 0.332 / 0.181 | 124,371 / 20,855 | 0.458 |
| CoBEVT | 0.319 / 0.294 / 0.168 | 0.301 / 0.277 / 0.158 | 98,276 / 10,781 | 0.410 |
| V2X-ViT (OpenCOOD recipe, ep31) | 0.318 / 0.274 / 0.107 | 0.300 / 0.259 / 0.101 | 102,982 / 25,941 | 0.352 |

- **CoBEVT is the weakest baseline on both datasets**; F-Cooper and AttFuse swap places (V2V4Real 0.462 vs 0.458, almost tied;
  UrbanIng 0.332 vs 0.352). AP@0.5 (B) is 0.11–0.13 lower.
- **Precision is higher** (0.86–0.90 vs 0.74–0.81), so the gap comes from missed vehicles.

**Uncertainty methods on UrbanIng-V2X:**
- All 18 uncertainty runs are done (the table shows the main ones).
- All numbers: `results/thesis_work_overview.md` (section 9.2).

| Detector | Method | AP@0.5 (B) | ΔAP@0.5 B (V2V4Real) | Reg. ECE (B) | NLL (B) | NLL (A) |
|---|---|---|---|---|---|---|
| F-Cooper | Baseline + Laplace last layer | 0.331 | ±0.0 (±0.0) | 0.165 | 60.7 | 84.5 |
| F-Cooper | Baseline + Laplace full network | 0.334 | +0.3 (−0.8) | 0.144 | 27.2 | 45.8 |
| F-Cooper | VN-ES | 0.345 | +1.3 (−4.4) | **0.099** | 5.3 | 10.3 |
| F-Cooper | VN-β-NLL | 0.211 | −12.1 (−12.0) | 0.135 | 9.4 | 24.4 |
| F-Cooper | MC-dropout p = 0.7 | 0.283 | −4.9 (−5.5) | 0.114 | 14.8 | 26.5 |
| AttFuse | Baseline + Laplace last layer | 0.352 | ±0.0 (±0.0) | 0.159 | 32.0 | 43.5 |
| AttFuse | Baseline + Laplace full network | 0.354 | +0.2 (−0.3) | 0.148 | 17.2 | 26.8 |
| AttFuse | VN-β-NLL | 0.378 | +2.6 (+2.4) | 0.120 | 4.7 | 13.4 |
| AttFuse | VN-ES | 0.239 | −11.3 (−11.6) | 0.139 | 14.1 | 19.2 |
| AttFuse | MC-dropout p = 0.7 | 0.350 | −0.2 (−1.3) | 0.121 | 6.2 | 11.6 |
| CoBEVT | Baseline + Laplace last layer | 0.294 | ±0.0 (+0.1) | 0.184 | 88.0 | 116.0 |
| CoBEVT | Baseline + Laplace full network | 0.300 | +0.6 (+0.9) | 0.155 | 24.8 | 43.7 |
| CoBEVT | VN-β-NLL | 0.265 | −2.9 (+0.4) | **0.110** | 5.6 | 10.3 |
| CoBEVT | VN-ES | 0.304 | +1.0 (−1.2) | 0.123 | 8.5 | 11.6 |
| CoBEVT | MC-dropout p = 0.7 | 0.276 | −1.8 (−4.3) | 0.140 | 12.8 | 21.1 |

- **The effect on detection mostly repeats V2V4Real.** VN-ES is the exception: it helps on UrbanIng, but costs AP on V2V4Real.
- **Calibration is worse than on V2V4Real** in 17 of 18 runs (reg. ECE +0.003 to +0.044).
- **The variance networks calibrate best.** Last-layer Laplace alone calibrates worst; full-network Laplace keeps the AP
  (+0.2 to +0.6) and cuts the last-layer NLL by 46–72 %.
- **With two-wheelers (A) the NLL is 1.3–2.9× higher**, while reg. ECE changes by at most 0.004.

## Asynchronous (time-delayed) training (in progress)

Real V2V messages arrive late. With `async: true` and `async_mode: 'sim'` (configs in `opencood/hypes_yaml/async/`),
the other car's LiDAR scan and pose come from **100 ms (1 frame) earlier**; the ego scan stays current. Each async
config is its thesis baseline with only the delay switched on. Every model is tested on V2V4Real with the delay
**off and on** (score threshold 0.2, checkpoint by lowest OPV2V val. detection loss, epochs 31–60).

| Detector | Model | Delay at test | AP@0.3 | AP@0.5 | AP@0.7 | TP / FP @0.5 |
|---|---|---|---|---|---|---|
| F-Cooper | Baseline (ep59) | off | 0.521 | 0.462 | 0.158 | 18,966 / 6,123 |
| F-Cooper | Baseline (ep59) | on | 0.501 | 0.418 | 0.132 | 18,034 / 7,040 |
| F-Cooper | Async (ep59) | off | 0.307 | 0.273 | 0.124 | 11,258 / 3,695 |
| F-Cooper | Async (ep59) | on | 0.289 | 0.241 | 0.112 | 10,526 / 4,293 |
| AttFuse | Baseline (ep51) | off | 0.505 | 0.458 | 0.196 | 19,096 / 6,552 |
| AttFuse | Baseline (ep51) | on | 0.488 | 0.423 | 0.178 | 18,352 / 7,281 |
| AttFuse | Async | off / on | ⏳ | ⏳ | ⏳ | ⏳ |

- The 100 ms delay costs the normal F-Cooper 4.4 and the normal AttFuse 3.5 AP@0.5 points.
- The async-trained F-Cooper is much worse with and without delay (~40 % fewer true positives), so async training does
  not recover the delay loss here.
- AttFuse async finished training on 2026-12-04; checkpoint selection and the two async tests are running.
  CoBEVT is not part of this experiment.
- Results: `opencood/logs/eval_async_v2v4real/README.md`; details: `results/thesis_work_overview.md` (section 9.4).

## Where things are

| Path | Content |
|---|---|
| `opencood/hypes_yaml/{fcooper,attfuse,cobevt}/` | Configs: baseline, `_VN_ES` (Energy Score), `_VN_NLL` (β-NLL), `_MC` (dropout) |
| `opencood/hypes_yaml/v2xvit/` | V2X-ViT configs: `_ocd_recipe` (baseline), `_ocd_recipe_VN_ES`, `_ocd_recipe_VN_NLL`, `_ocd_recipe_MC` (dropout) |
| `opencood/hypes_yaml/async/` | Async (100 ms delay) training configs |
| `results/thesis_work_overview.md` | Full write-up: configs, runs, all result tables, findings |
| `opencood/models/*_VN.py`, `*_MC.py` | Detectors with a variance head / with MC-dropout (each VN model is its baseline plus the head from `sub_modules/var_head.py`) |
| `opencood/loss/point_pillar_VN_loss_ES.py`, `point_pillar_VN_loss_NLL.py` | Energy Score and β-NLL losses (shared part in `point_pillar_VN_loss_base.py`) |
| `opencood/uncertainty_laplace/` | Laplace: `diagonal_laplace.py` (curvature, prior, predictive), `compute_laplace.py` (fit on OPV2V train), `inference_laplace.py` (test) |
| `opencood/tools/` | Training, checkpoint selection (`det_val_loss.py`), inference (baseline, VN, MC-dropout) and visualization scripts |
| `opencood/tools/extra_gt.py` | Scores the same predictions against a second label set (`--extra_gt_dir`, used for UrbanIng-V2X) |
| `results/scripts/` | Evaluation batch scripts (V2V4Real, UrbanIng-V2X) and the LiDAR figure scripts |
| `metrics/` | Regression ECE + NLL (`calibration_utils.py`) and the BEV uncertainty heatmap (`plot_heatmap.py`) |

