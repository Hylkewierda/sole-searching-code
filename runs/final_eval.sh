#!/bin/bash
# Evaluation of the final runs (trained on ws6 by runs/final_synth.sh and runs/final_mixing.sh) on the Mac,
# where the test sets live: camera 1 and camera 2 (full and countable shoes) and Open Images test300.
# Only weights/best.pt of each run is needed here (copied from ws6 to WORK_ROOT/models/runs).
# Steps that already have a report are skipped, so the script can be restarted.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
# each step grows the FiftyOne database by ~1-1.5 GB (70 models); a full disk crashes it (22 and 24 Oct 2026)
MIN_FREE_GB=4
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge $MIN_FREE_GB ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free (need $MIN_FREE_GB)"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
NAMES=()
for s in 0 1 2 3 4; do
  NAMES+=(p9_4000_s$s p9_500_s$s)
  for cam in 1 2; do for k in 50 200 1000; do
    [ $cam = 1 ] && r=oct_real$k || r=cam2_real$k
    NAMES+=(mix_p9_4000_cam${cam}_real${k}_s$s mix_${r}_s$s)
  done; done
done
P=()
for n in "${NAMES[@]}"; do
  w=$M/final_${n%_s*}_yolo26n_s${n##*_s}/weights/best.pt
  [ -f "$w" ] || { echo "missing $w"; exit 1; }
  P+=(--pred $n=$w)
done
E1=$L/data/eval/labels/export_countable.json; E2=$L/data/eval/labels/export_cam2.json
for cam in 1 2; do
  [ $cam = 1 ] && GT=$E1 || GT=$E2
  out=data/eval/results_final_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-final-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  Q=(); for n in "${NAMES[@]}"; do Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-final-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
done
O=$WORK_ROOT/logs/eval_runs/oi_eval_test300_final
[ -f $O/report.md ] || step eval_oi sh -c "$PY eval/evaluate.py --gt $WORK_ROOT/datasets/oi_eval_test300/gt.json --out $O --dataset-name oi-test300-final ${P[*]} > $LOG/eval_oi.log 2>&1"
echo "done $(date)" > $LOG/final_eval.done
