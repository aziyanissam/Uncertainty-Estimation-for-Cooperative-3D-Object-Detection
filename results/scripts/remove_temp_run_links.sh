#!/bin/bash
# After the AttFuse async test chain (pid 715267) and the V2X-ViT Laplace chain have finished, remove the temporary
# links opencood/logs/point_pillar_{attfuse_async,v2xvit_ocd_recipe}_* (runs moved to saved_logs on 2026-12-04) and
# repoint any eval links the chains made through them. Log: results/scripts/remove_temp_run_links.out
cd /data/s2/aziya_master/V2V4Real
echo "waiting: $(date -u)"
while kill -0 715267 2>/dev/null; do sleep 300; done
echo "AttFuse async chain done: $(date -u)"
until grep -q "Laplace start" results/scripts/v2xvit_ocd_recipe_laplace.out && ! pgrep -f v2xvit_ocd_recipe_laplace.sh >/dev/null; do sleep 300; done
echo "Laplace chain done: $(date -u)"
rm -f opencood/logs/point_pillar_attfuse_async_2026_12_03_04_51_59 opencood/logs/point_pillar_v2xvit_ocd_recipe_2026_11_25_11_29_03
bash results/scripts/repoint_ckpt_links.sh
echo "DONE $(date -u)"
