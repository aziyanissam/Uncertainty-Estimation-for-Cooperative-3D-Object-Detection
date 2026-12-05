#!/bin/bash
# After F-Cooper async training finishes:
#   1. checkpoint selection: lowest OPV2V validation detection loss, epochs 31-60 (same rule as every thesis run;
#      the run config has async on, so validation uses the same 100 ms delay as training)
#   2. V2V4Real test (score threshold 0.2), three runs:
#        fcooper_async_best_ep<N>_delay_off   async model, no delay at test  -> compare with baseline 0.462
#        fcooper_async_best_ep<N>_delay_on    async model, 100 ms delay at test
#        fcooper_baseline_best_ep59_delay_on  thesis baseline, 100 ms delay at test (fair reference for delay_on)
#   3. summary table in opencood/logs/eval_async_v2v4real/README.md
# Log: results/scripts/fcooper_async_after_train.out
set -u
cd /data/s2/aziya_master/V2V4Real
PY=/home/sysgen/.conda/envs/v2v4real/bin/python
GPU=1
TRAIN_LOG=opencood/logs/train_fcooper_async_20261201_112401.log
RUN=opencood/logs/point_pillar_fcooper_async_2026_12_01_11_24_07
BASE_RUN=/data/s2/aziya_master/saved_logs/point_pillar_fcooper_baseline_2026_09_24_17_40_14
BASE_CFG=opencood/logs/eval_metrics5/fcooper_base/config.yaml   # baseline test config (dataset v2v4real, async false)
SEL=results/checkpoint_selection/fcooper_async_val_loss.csv
OUT=opencood/logs/eval_async_v2v4real
TEST_DIR=/data/s3/aziya_master_workspace/v2v4real_data/test

echo "waiting for training to finish: $(date -u)"
until grep -q "EXIT CODE" $TRAIN_LOG; do sleep 120; done
echo "training finished: $(tail -1 $TRAIN_LOG)  $(date -u)"
if ! grep -q "EXIT CODE 0" $TRAIN_LOG || [ ! -f $RUN/net_epoch60.pth ]; then
  echo "training did not finish cleanly (no EXIT CODE 0 or no net_epoch60.pth) - stopping"; exit 1
fi

# 1. checkpoint selection
mkdir -p results/checkpoint_selection
CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/det_val_loss.py $RUN 31 60 $SEL || { echo "selection failed"; exit 1; }
BEST=$($PY -c "
import csv; r=list(csv.DictReader(open('$SEL'))); b=min(r,key=lambda x: float(x['det_loss'])); print(int(float(b['ckpt_epoch'])))")
echo "best epoch: $BEST  $(date -u)"

# 2. test folders + inference
mkdir -p $OUT
make_test () {  # name  ckpt  src_config  async(true|false)
  local D=$OUT/$1
  mkdir -p $D
  ln -sfn $(realpath $2) $D/$(basename $2)
  sed -e 's|^dataset: .*|dataset: v2v4real|' \
      -e "s|^validate_dir: .*|validate_dir: $TEST_DIR|" \
      -e "s|^  async: .*|  async: $4|" $3 > $D/config.yaml
  grep -qE "^dataset: v2v4real$" $D/config.yaml && grep -qE "^  async: $4$" $D/config.yaml || { echo "config edit failed for $1"; exit 1; }
  echo "inference $1: $(date -u)"
  CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/inference.py --model_dir $D --fusion_method intermediate > $D/infer.log 2>&1
  echo "  exit $?  $(grep -m1 'The range is ,' $D/infer.log)"
}
make_test fcooper_async_best_ep${BEST}_delay_off $RUN/net_epoch${BEST}.pth $RUN/config.yaml false
make_test fcooper_async_best_ep${BEST}_delay_on  $RUN/net_epoch${BEST}.pth $RUN/config.yaml true
make_test fcooper_baseline_best_ep59_delay_on    $BASE_RUN/net_epoch59.pth $BASE_CFG     true

# 3. summary
$PY - <<EOF
import re, os
out = "$OUT"
rows = [("F-Cooper baseline (ep59)", "off", "opencood/logs/eval_metrics5/fcooper_base"),
        ("F-Cooper baseline (ep59)", "on (100 ms)", out + "/fcooper_baseline_best_ep59_delay_on"),
        ("F-Cooper async (ep$BEST)", "off", out + "/fcooper_async_best_ep${BEST}_delay_off"),
        ("F-Cooper async (ep$BEST)", "on (100 ms)", out + "/fcooper_async_best_ep${BEST}_delay_on")]
def rd(p):
    d = {}
    for l in open(p + "/eval.yaml"):
        m = re.match(r'^(ap_30|ap_50|ap_70|tp_50|fp_50): (\S+)', l)
        if m: d[m[1]] = float(m[2])
    return d
lines = ["# F-Cooper async vs baseline on V2V4Real test", "",
         "Score threshold 0.2, 1,993 frames. Delay = non-ego CAV LiDAR + pose from 100 ms (1 frame) earlier.",
         "Async model trained with the same delay (config opencood/hypes_yaml/async/point_pillar_fcooper_async.yaml),",
         "checkpoint chosen by lowest OPV2V val. detection loss over epochs 31-60 (results/checkpoint_selection/fcooper_async_val_loss.csv).", "",
         "| Model | Delay at test | AP@0.3 | AP@0.5 | AP@0.7 | TP / FP @0.5 |", "|---|---|---|---|---|---|"]
for name, delay, p in rows:
    try:
        d = rd(p)
        lines.append(f"| {name} | {delay} | {d['ap_30']:.3f} | {d['ap_50']:.3f} | {d['ap_70']:.3f} | {int(d['tp_50']):,} / {int(d['fp_50']):,} |")
    except Exception as e:
        lines.append(f"| {name} | {delay} | missing ({e}) | | | |")
open(out + "/README.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
EOF
echo "ALL DONE $(date -u)"
