#!/bin/bash
# Waits for the F-Cooper async test chain (fcooper_async_after_train.sh, PID 3431133) to exit,
# then starts AttFuse async training on GPU 1.
# Config: opencood/hypes_yaml/async/point_pillar_intermediate_fusion_async.yaml
# Log: opencood/logs/train_attfuse_async_<start time>.log (ends "EXIT CODE n").
cd /data/s2/aziya_master/V2V4Real
echo "waiting for F-Cooper async tests: $(date -u)"
while kill -0 3431133 2>/dev/null; do sleep 120; done
echo "F-Cooper chain ended: $(tail -1 results/scripts/fcooper_async_after_train.out)  $(date -u)"
LOG=opencood/logs/train_attfuse_async_$(date +%Y%m%d_%H%M%S).log
echo "training log: $LOG"
echo "start $(date -u)" > $LOG
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/sysgen/.conda/envs/v2v4real/bin/python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/async/point_pillar_intermediate_fusion_async.yaml >> $LOG 2>&1
echo "EXIT CODE $?" >> $LOG
echo "training finished: $(date -u)"
