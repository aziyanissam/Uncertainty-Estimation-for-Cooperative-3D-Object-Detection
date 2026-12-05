#!/bin/bash
# V2X-ViT MC-dropout (p 0.2) on the ocd_recipe: config opencood/hypes_yaml/v2xvit/point_pillar_v2xvit_ocd_recipe_MC.yaml.
# Waits until a GPU is free, then trains there (60 epochs, batch 2).
#   GPU 0 counts as free when the CoBEVT ocd_recipe eval chain (pid 715268) has exited and GPU 0 uses < 10 GB.
#   GPU 1 counts as free when the AttFuse async chain (pid 715267) has exited and GPU 1 uses < 10 GB.
# Log: results/scripts/v2xvit_ocd_recipe_MC_train.out (launcher), training log opencood/logs/train_v2xvit_ocd_recipe_MC_<ts>.log (ends "EXIT CODE n").
cd /data/s2/aziya_master/V2V4Real
PY=/home/sysgen/.conda/envs/v2v4real/bin/python
CFG=opencood/hypes_yaml/v2xvit/point_pillar_v2xvit_ocd_recipe_MC.yaml
declare -A CHAIN=([0]=715268 [1]=715267)
echo "waiting for a free GPU: $(date -u)"
GPU=
while [ -z "$GPU" ]; do
  for g in 0 1; do
    if ! kill -0 ${CHAIN[$g]} 2>/dev/null; then
      used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      if [ "$used" -lt 10000 ]; then GPU=$g; break; fi
    fi
  done
  [ -z "$GPU" ] && sleep 120
done
TS=$(date +%Y%m%d_%H%M%S)
LOG=opencood/logs/train_v2xvit_ocd_recipe_MC_$TS.log
echo "GPU $GPU free -> training start $(date -u), log $LOG"
echo "start $(date -u) GPU $GPU" > $LOG
CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY opencood/tools/train.py --hypes_yaml $CFG >> $LOG 2>&1
echo "EXIT CODE $?" >> $LOG
echo "training ended $(date -u): $(tail -1 $LOG)"
