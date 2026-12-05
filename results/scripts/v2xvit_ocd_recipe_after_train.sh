#!/bin/bash
# After the V2X-ViT ocd_recipe training finishes:
#   1. checkpoint selection: lowest OPV2V validation detection loss, epochs 31-60 (same rule as every thesis run)
#   2. V2V4Real test (score threshold 0.2)
#        -> opencood/logs/eval_final_v2v4real/v2xvit_ocd_recipe_best_ep<N>/
#   3. UrbanIng-V2X test (all 34 seq, 6,800 frames), one pass scoring both label sets:
#        label set A (with two-wheelers) = validate_dir test_with_2w, label set B (no two-wheelers) = --extra_gt_dir test_no_2w
#        full output -> /data/s3/aziya_master_workspace/urbaning_v2x/eval_metrics5/v2xvit_ocd_recipe_base/
#        final folder -> opencood/logs/eval_final_urbaning_v2x/v2xvit_ocd_recipe_best_ep<N>/ (eval.yaml = B, eval_with_2w.yaml = A)
# Log: results/scripts/v2xvit_ocd_recipe_after_train.out
set -u
cd /data/s2/aziya_master/V2V4Real
PY=/home/sysgen/.conda/envs/v2v4real/bin/python
GPU=0
TRAIN_LOG=opencood/logs/train_v2xvit_ocd_recipe_resume_20261201_112155.log
RUN=opencood/logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03
SEL=results/checkpoint_selection/v2xvit_ocd_recipe_val_loss.csv
V2V_TEST=/data/s3/aziya_master_workspace/v2v4real_data/test
URB=/data/s3/aziya_master_workspace/urbaning_v2x
URB_A=$URB/opencood/test_with_2w
URB_B=$URB/opencood/test_no_2w

echo "waiting for training to finish: $(date -u)"
until grep -aq "EXIT CODE" $TRAIN_LOG; do sleep 120; done
echo "training finished: $(tail -1 $TRAIN_LOG)  $(date -u)"
if ! grep -aq "EXIT CODE 0" $TRAIN_LOG || [ ! -f $RUN/net_epoch60.pth ]; then
  echo "training did not finish cleanly (no EXIT CODE 0 or no net_epoch60.pth) - stopping"; exit 1
fi

# 1. checkpoint selection
mkdir -p results/checkpoint_selection
CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/det_val_loss.py $RUN 31 60 $SEL || { echo "selection failed"; exit 1; }
BEST=$($PY -c "
import csv; r=list(csv.DictReader(open('$SEL'))); b=min(r,key=lambda x: float(x['det_loss'])); print(int(float(b['ckpt_epoch'])))")
echo "best epoch: $BEST  $(date -u)"
CKPT=$(realpath $RUN/net_epoch${BEST}.pth)
NAME=v2xvit_ocd_recipe_best_ep${BEST}

make_cfg () {  # out_config  validate_dir
  sed -e 's|^dataset: .*|dataset: v2v4real|' -e "s|^validate_dir: .*|validate_dir: $2|" $RUN/config.yaml > $1
  grep -qE "^dataset: v2v4real$" $1 && grep -qE "^validate_dir: $2$" $1 || { echo "config edit failed for $1"; exit 1; }
}

# 2. V2V4Real
D=opencood/logs/eval_final_v2v4real/$NAME
mkdir -p $D; ln -sfn $CKPT $D/net_epoch${BEST}.pth; make_cfg $D/config.yaml $V2V_TEST
echo "V2V4Real inference: $(date -u)"
CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/inference.py --model_dir $D --fusion_method intermediate > $D/infer.log 2>&1
echo "  exit $?"; cat $D/eval.yaml

# 3. UrbanIng-V2X
U=$URB/eval_metrics5/v2xvit_ocd_recipe_base
mkdir -p $U; ln -sfn $CKPT $U/net_epoch${BEST}.pth; make_cfg $U/config.yaml $URB_A
echo "UrbanIng-V2X inference: $(date -u)"
CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/inference.py --model_dir $U --fusion_method intermediate --extra_gt_dir $URB_B > $U/infer.log 2>&1
echo "  exit $?"
F=opencood/logs/eval_final_urbaning_v2x/$NAME
mkdir -p $F
cp $U/config.yaml $U/infer.log $F/
cp $U/eval.yaml $F/eval_with_2w.yaml
cp $U/extra_gt_test_no_2w/eval.yaml $F/eval.yaml
ln -sfn $CKPT $F/net_epoch${BEST}.pth
ln -sfn $U $F/full_output
echo "label set B (main):"; cat $F/eval.yaml
echo "label set A (with 2w):"; cat $F/eval_with_2w.yaml
echo "ALL DONE $(date -u)"
