#!/bin/bash
# AttFuse async test chain (same protocol as results/scripts/fcooper_async_after_train.sh):
#   0. right away: thesis AttFuse baseline (ep51), 100 ms delay at test (does not need the async run)
#   1. after training: checkpoint selection = lowest OPV2V val. detection loss, epochs 31-60
#      (run config has async on, so validation uses the same 100 ms delay as training)
#   2. V2V4Real test (score threshold 0.2): attfuse_async_best_ep<N>_delay_off / _delay_on
#   3. AttFuse table appended to opencood/logs/eval_async_v2v4real/README.md
# Log: results/scripts/attfuse_async_after_train.out
set -u
cd /data/s2/aziya_master/V2V4Real
PY=/home/sysgen/.conda/envs/v2v4real/bin/python
GPU=1
TRAIN_LOG=opencood/logs/train_attfuse_async_20261203_045154.log
RUN=opencood/logs/point_pillar_attfuse_async_2026_12_03_04_51_59
BASE_RUN=/data/s2/aziya_master/saved_logs/point_pillar_attfuse_baseline_Exp2_2026_10_03_08_30_30
BASE_CFG=opencood/logs/eval_metrics5/attfuse_base/config.yaml   # baseline test config (v2v4real, async false, thr 0.2)
SEL=results/checkpoint_selection/attfuse_async_val_loss.csv
OUT=opencood/logs/eval_async_v2v4real
TEST_DIR=/data/s3/aziya_master_workspace/v2v4real_data/test
mkdir -p $OUT

make_test () {  # name  ckpt  src_config  async(true|false)
  local D=$OUT/$1
  mkdir -p $D
  ln -sfn $(realpath $2) $D/$(basename $2)
  sed -e 's|^dataset: .*|dataset: v2v4real|' \
      -e "s|^validate_dir: .*|validate_dir: $TEST_DIR|" \
      -e "s|^  async: .*|  async: $4|" \
      -e 's|^    score_threshold: .*|    score_threshold: 0.2|' $3 > $D/config.yaml
  grep -qE "^dataset: v2v4real$" $D/config.yaml && grep -qE "^  async: $4$" $D/config.yaml \
    && grep -qE "^    score_threshold: 0.2$" $D/config.yaml || { echo "config edit failed for $1"; exit 1; }
  echo "inference $1: $(date -u)"
  CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/inference.py --model_dir $D --fusion_method intermediate > $D/infer.log 2>&1
  echo "  exit $?"; cat $D/eval.yaml
}

# 0. baseline with delay (independent of the async training)
make_test attfuse_baseline_best_ep51_delay_on $BASE_RUN/net_epoch51.pth $BASE_CFG true

echo "waiting for training to finish: $(date -u)"
until grep -aq "EXIT CODE" $TRAIN_LOG; do sleep 120; done
echo "training finished: $(tail -1 $TRAIN_LOG)  $(date -u)"
if ! grep -aq "EXIT CODE 0" $TRAIN_LOG || [ ! -f $RUN/net_epoch60.pth ]; then
  echo "training did not finish cleanly (no EXIT CODE 0 or no net_epoch60.pth) - stopping"; exit 1
fi

# 1. checkpoint selection
CUDA_VISIBLE_DEVICES=$GPU $PY opencood/tools/det_val_loss.py $RUN 31 60 $SEL || { echo "selection failed"; exit 1; }
BEST=$($PY -c "
import csv; r=list(csv.DictReader(open('$SEL'))); b=min(r,key=lambda x: float(x['det_loss'])); print(int(float(b['ckpt_epoch'])))")
echo "best epoch: $BEST  $(date -u)"

# 2. tests
make_test attfuse_async_best_ep${BEST}_delay_off $RUN/net_epoch${BEST}.pth $RUN/config.yaml false
make_test attfuse_async_best_ep${BEST}_delay_on  $RUN/net_epoch${BEST}.pth $RUN/config.yaml true

# 3. summary (appended)
$PY - <<EOF
import re
out = "$OUT"
rows = [("AttFuse baseline (ep51)", "off", "opencood/logs/eval_metrics5/attfuse_base"),
        ("AttFuse baseline (ep51)", "on (100 ms)", out + "/attfuse_baseline_best_ep51_delay_on"),
        ("AttFuse async (ep$BEST)", "off", out + "/attfuse_async_best_ep${BEST}_delay_off"),
        ("AttFuse async (ep$BEST)", "on (100 ms)", out + "/attfuse_async_best_ep${BEST}_delay_on")]
def rd(p):
    d = {}
    for l in open(p + "/eval.yaml"):
        m = re.match(r'^(ap_30|ap_50|ap_70|tp_50|fp_50): (\S+)', l)
        if m: d[m[1]] = float(m[2])
    return d
lines = ["", "# AttFuse async vs baseline on V2V4Real test", "",
         "Same protocol as F-Cooper. Config opencood/hypes_yaml/async/point_pillar_intermediate_fusion_async.yaml,",
         "selection results/checkpoint_selection/attfuse_async_val_loss.csv (epochs 31-60).", "",
         "| Model | Delay at test | AP@0.3 | AP@0.5 | AP@0.7 | TP / FP @0.5 |", "|---|---|---|---|---|---|"]
for name, delay, p in rows:
    try:
        d = rd(p)
        lines.append(f"| {name} | {delay} | {d['ap_30']:.3f} | {d['ap_50']:.3f} | {d['ap_70']:.3f} | {int(d['tp_50']):,} / {int(d['fp_50']):,} |")
    except Exception as e:
        lines.append(f"| {name} | {delay} | missing ({e}) | | | |")
open(out + "/README.md", "a").write("\n".join(lines) + "\n")
print("\n".join(lines))
EOF
echo "ALL DONE $(date -u)"
