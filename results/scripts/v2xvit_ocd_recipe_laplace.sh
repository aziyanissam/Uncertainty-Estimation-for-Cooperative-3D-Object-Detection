#!/bin/bash
# Laplace (last layer = heads, then full network) on the V2X-ViT ocd_recipe baseline (ckpt ep31), same steps as CoBEVT:
#   compute_laplace.py (OPV2V train; ggn for heads, sampled_fisher for full; prior auto)
#   -> inference_laplace.py on V2V4Real test   : opencood/logs/eval_metrics5/v2xvit_ocd_recipe_lap_{ll,full}
#   -> inference_laplace.py on UrbanIng-V2X     : $URB/eval_metrics5/v2xvit_ocd_recipe_lap_{ll,full} (eval.yaml = set A,
#                                                 extra_gt_test_no_2w/eval.yaml = set B)
#   curvature files: /data/s2/aziya_master/saved_logs/point_pillar_v2xvit_ocd_recipe_ep31_laplace_{ggn,full}
# JVP samples: script default 20 (same as CoBEVT full Laplace).
# GPU: waits until the V2X-ViT MC training has taken a GPU, then for the OTHER GPU to be free
#   (its eval chain exited and < 10 GB used).
# Log: results/scripts/v2xvit_ocd_recipe_laplace.out
set -u
cd /data/s2/aziya_master/V2V4Real
PY=/home/sysgen/.conda/envs/v2v4real/bin/python
CKPT=$(realpath opencood/logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03/net_epoch31.pth)
SRC=opencood/logs/eval_final_v2v4real/v2xvit_ocd_recipe_best_ep31          # V2V4Real test config (thr 0.2)
URB=/data/s3/aziya_master_workspace/urbaning_v2x
URB_CFG=$URB/eval_metrics5/v2xvit_ocd_recipe_base/config.yaml                # UrbanIng set A config (max_num 300)
URB_B=$URB/opencood/test_no_2w
SAVED=/data/s2/aziya_master/saved_logs
declare -A CHAIN=([0]=715268 [1]=715267)

echo "waiting for the MC training to take a GPU: $(date -u)"
until grep -q "GPU . free" results/scripts/v2xvit_ocd_recipe_MC_train.out 2>/dev/null; do sleep 120; done
MCGPU=$(grep -o "GPU . free" results/scripts/v2xvit_ocd_recipe_MC_train.out | head -1 | cut -d' ' -f2)
GPU=$((1 - MCGPU))
echo "MC on GPU $MCGPU -> Laplace waits for GPU $GPU: $(date -u)"
while kill -0 ${CHAIN[$GPU]} 2>/dev/null || \
      [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -ge 10000 ]; do
  sleep 120
done
echo "GPU $GPU free -> Laplace start $(date -u)"

for S in "heads ggn ll" "full full full"; do
  set -- $S; SCOPE=$1; CDIR=$SAVED/point_pillar_v2xvit_ocd_recipe_ep31_laplace_$2; TAG=v2xvit_ocd_recipe_lap_$3
  echo "== scope $SCOPE: curvature -> $CDIR  $(date -u)"
  mkdir -p $CDIR
  CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/compute_laplace.py --model_dir $SRC --laplace_dir $CDIR \
    --param_scope $SCOPE > $CDIR/compute.log 2>&1
  echo "  exit $?"; [ -f $CDIR/laplace_diag.pt ] || { echo "no laplace_diag.pt - stopping"; exit 1; }

  for DS in v2v urb; do
    if [ $DS = v2v ]; then D=opencood/logs/eval_metrics5/$TAG; CFG=$SRC/config.yaml; EXTRA=""
    else D=$URB/eval_metrics5/$TAG; CFG=$URB_CFG; EXTRA="--extra_gt_dir $URB_B"; fi
    mkdir -p $D/model; cp $CFG $D/model/config.yaml; ln -sfn $CKPT $D/model/net_epoch31.pth
    ln -sfn $CDIR/laplace_diag.pt $D/laplace_diag.pt
    echo "  inference $DS -> $D  $(date -u)"
    CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/inference_laplace.py --model_dir $D/model --laplace_dir $D \
      --param_scope $SCOPE $EXTRA > $D/infer.log 2>&1
    echo "  exit $?"; cat $D/eval.yaml
    [ $DS = urb ] && { echo "  set B:"; cat $D/extra_gt_test_no_2w/eval.yaml; }
  done
done
echo "ALL DONE $(date -u)"
