#!/bin/bash
# Resume V2X-ViT OpenCOOD-recipe training from the last checkpoint (net_epoch36.pth) on GPU 0.
# Run folder: opencood/logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03. Log: opencood/logs/train_v2xvit_ocd_recipe_resume_20261201_112155.log (ends "EXIT CODE n").
cd /data/s2/aziya_master/V2V4Real
echo "start $(date -u)" > opencood/logs/train_v2xvit_ocd_recipe_resume_20261201_112155.log
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/sysgen/.conda/envs/v2v4real/bin/python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/v2xvit/point_pillar_v2xvit_ocd_recipe.yaml --model_dir opencood/logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03 >> opencood/logs/train_v2xvit_ocd_recipe_resume_20261201_112155.log 2>&1
echo "EXIT CODE $?" >> opencood/logs/train_v2xvit_ocd_recipe_resume_20261201_112155.log
