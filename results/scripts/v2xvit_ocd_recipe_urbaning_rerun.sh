#!/bin/bash
# Re-run of step 3 of v2xvit_ocd_recipe_after_train.sh (UrbanIng-V2X), first try crashed:
# a frame has 102 GT boxes but the V2X-ViT config has postprocess.max_num 100 (GT padding size only).
# Set max_num 300 (same as CoBEVT test configs); predictions and scores are not affected.
set -u
cd /data/s2/aziya_master/V2V4Real
PY=/home/sysgen/.conda/envs/v2v4real/bin/python
URB=/data/s3/aziya_master_workspace/urbaning_v2x
U=$URB/eval_metrics5/v2xvit_ocd_recipe_base
F=opencood/logs/eval_final_urbaning_v2x/v2xvit_ocd_recipe_best_ep31
sed -i 's|^  max_num: 100$|  max_num: 300|' $U/config.yaml
grep -q "^  max_num: 300$" $U/config.yaml || { echo "max_num edit failed"; exit 1; }
echo "UrbanIng-V2X inference: $(date -u)"
CUDA_VISIBLE_DEVICES=0 $PY opencood/tools/inference.py --model_dir $U --fusion_method intermediate --extra_gt_dir $URB/opencood/test_no_2w > $U/infer.log 2>&1
echo "  exit $?"
mkdir -p $F
cp $U/config.yaml $U/infer.log $F/
cp $U/eval.yaml $F/eval_with_2w.yaml
cp $U/extra_gt_test_no_2w/eval.yaml $F/eval.yaml
ln -sfn $(realpath opencood/logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03/net_epoch31.pth) $F/net_epoch31.pth
ln -sfn $U $F/full_output
echo "label set B (main):"; cat $F/eval.yaml
echo "label set A (with 2w):"; cat $F/eval_with_2w.yaml
echo "ALL DONE $(date -u)"
