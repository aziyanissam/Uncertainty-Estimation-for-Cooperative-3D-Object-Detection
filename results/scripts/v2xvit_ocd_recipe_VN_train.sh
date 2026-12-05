#!/bin/bash
# Queue V2X-ViT VN-ES and VN-beta-NLL (ocd_recipe) training on GPUs as they become free.
# Current GPU jobs (2026-12-04):
#   GPU 0: V2X-ViT MC-dropout training  -> free when its log has "EXIT CODE"
#   GPU 1: AttFuse async tests, then V2X-ViT Laplace -> free when v2xvit_ocd_recipe_laplace.sh has exited
#          (its .out shows "ALL DONE" or the script process is gone after it started)
# The first GPU that frees up gets VN-ES, the second VN-beta-NLL. A GPU also has to use < 10 GB.
# Log: results/scripts/v2xvit_ocd_recipe_VN_train.out; training logs opencood/logs/train_v2xvit_ocd_recipe_VN_{es,betanll}_<ts>.log
cd /data/s2/aziya_master/V2V4Real
PY=/home/sysgen/.conda/envs/v2v4real/bin/python
MCLOG=opencood/logs/train_v2xvit_ocd_recipe_MC_20261204_152233.log
LAPOUT=results/scripts/v2xvit_ocd_recipe_laplace.out

gpu_free () {  # gpu -> 0 if its previous job is finished and memory is low
  local g=$1
  if [ $g = 0 ]; then grep -aq "EXIT CODE" $MCLOG || return 1
  else
    grep -q "Laplace start" $LAPOUT || return 1
    pgrep -f v2xvit_ocd_recipe_laplace.sh > /dev/null && return 1
  fi
  for u in 1 2 3; do  # memory must stay low for 3 checks (other users' jobs)
    [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 10000 ] || return 1
    sleep 20
  done
  return 0
}

launch () {  # gpu  config  tag
  local TS=$(date +%Y%m%d_%H%M%S); local LOG=opencood/logs/train_v2xvit_ocd_recipe_$3_$TS.log
  echo "$3 -> GPU $1, start $(date -u), log $LOG"
  ( echo "start $(date -u) GPU $1" > $LOG
    CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY opencood/tools/train.py --hypes_yaml $2 >> $LOG 2>&1
    echo "EXIT CODE $?" >> $LOG; echo "$3 training ended $(date -u): $(tail -1 $LOG)" ) &
}

echo "queue started $(date -u)"
QUEUE=("opencood/hypes_yaml/v2xvit/point_pillar_v2xvit_ocd_recipe_VN_ES.yaml VN_es" \
       "opencood/hypes_yaml/v2xvit/point_pillar_v2xvit_ocd_recipe_VN_NLL.yaml VN_betanll")
declare -A USED=()
i=0
while [ $i -lt ${#QUEUE[@]} ]; do
  for g in 0 1; do
    [ -n "${USED[$g]:-}" ] && continue
    if gpu_free $g; then set -- ${QUEUE[$i]}; launch $g $1 $2; USED[$g]=1; i=$((i+1)); sleep 60; break; fi
  done
  [ $i -lt ${#QUEUE[@]} ] && sleep 120
done
wait
echo "ALL TRAINING DONE $(date -u)"
