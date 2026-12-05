#!/bin/bash
# AttFuse async training (fixed 100 ms delay for non-ego CAVs) on GPU 1 (shared with F-Cooper async).
# Config: opencood/hypes_yaml/async/point_pillar_intermediate_fusion_async.yaml. Log: opencood/logs/train_attfuse_async_20261201_112725.log (ends "EXIT CODE n").
cd /data/s2/aziya_master/V2V4Real
echo "start $(date -u)" > opencood/logs/train_attfuse_async_20261201_112725.log
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/sysgen/.conda/envs/v2v4real/bin/python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/async/point_pillar_intermediate_fusion_async.yaml >> opencood/logs/train_attfuse_async_20261201_112725.log 2>&1
echo "EXIT CODE $?" >> opencood/logs/train_attfuse_async_20261201_112725.log
