#!/usr/bin/env bash
# Re-identification methods on the v1 passages (research question 4) on the workstation, 2 Nov 2026.
# Waits until runs/render_reid_v1.sh is done. M0 (colour histogram) and M1 (DINOv2, no training) on the test
# split with all four crop rules (A shoe, B shoe + hem, C pair, D pair + trouser legs). M3 (DINOv2 fine-tuned
# on the train split, reid/train.py defaults) for crops A and D, 5 seeds each; every model is evaluated on the
# test split with its own crop. Then reid/collect.py: one table over all conditions (summary.md).
# ws6 has no internet: HF_HUB_OFFLINE=1, DINOv2 comes from $HF_HOME. Finished steps are skipped, so the
# script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
export HF_HUB_OFFLINE=1
PY=baselines/.venv/bin/python
R=$WORK_ROOT/renders
OUT=$WORK_ROOT/eval/reid_v1
M=$WORK_ROOT/models/reid_v1
LOG=$WORK_ROOT/logs/reid_v1_methods; mkdir -p "$LOG" "$OUT" "$M"
while [ ! -f "$WORK_ROOT/logs/reid_v1/reid_v1.done" ]; do sleep 300; done
echo "commit $(git rev-parse --short HEAD) start $(date)"

step() {   # name, file that marks the step done, command...
  local name=$1 done_file=$2; shift 2
  [ -f "$done_file" ] && { echo "$(date '+%m-%d %H:%M') skip $name"; return; }
  echo "$(date '+%m-%d %H:%M') start $name"
  "$@" > "$LOG/$name.log" 2>&1 && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
}

for m in m0 m1; do
  step eval_$m "$OUT/results_$m.json" $PY -m reid.evaluate "$R/reid_v1_test" --method $m --crops A B C D --out "$OUT"
done
for crop in A D; do
  for s in 0 1 2 3 4; do
    n=m3_${crop}_s$s
    step train_$n "$M/$n/model.pt" $PY -m reid.train "$R/reid_v1_train" --crop $crop --seed $s --out "$M/$n"
    [ -f "$M/$n/model.pt" ] && step eval_$n "$OUT/results_$n.json" $PY -m reid.evaluate "$R/reid_v1_test" \
      --method m1 --weights "$M/$n/model.pt" --crops $crop --name $n --out "$OUT"
  done
done
$PY -m reid.collect "$OUT" > "$OUT/summary.md" 2> "$LOG/collect.log"
echo "$(date '+%m-%d %H:%M') done: $(ls "$OUT"/results_*.json | wc -l) result files"
echo "done $(date)" > "$LOG/reid_v1_methods.done"
