#!/bin/bash
# Evaluation of the 4000-render ablation (runs/final_ablation_4000.sh, trained on ws6) on the Mac, where the test sets live:
# camera 1 and camera 2 (full and countable shoes) and Open Images test300, then a two-level bootstrap per camera
# set (eval/bootstrap_map.py). The reference is pilot 9 with the same
# 4000 renders (final_p9_4000, from runs/final_synth.sh), so all 30 models are chosen and trained the same way.
# FiftyOne datasets are deleted after each report (--drop-dataset): the Mac disk is nearly full.
# Only weights/best.pt of each run is needed here (copied from ws6 to WORK_ROOT/models/runs).
# Steps that already have a report are skipped, so the script can be restarted.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_ablation_4000_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
# each step grows the FiftyOne database by ~0.5 GB (30 models) and drops it again (--drop-dataset); a full disk
# crashes it (22 and 24 Oct 2026), so stop below 2 GB free
MIN_FREE_GB=2
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge $MIN_FREE_GB ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free (need $MIN_FREE_GB)"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
P=()
for s in 0 1 2 3 4; do
  for c in p9_4000 abl4000_no_look abl4000_no_layout abl4000_no_swing abl4000_no_blur abl4000_no_bikes; do
    w=$M/final_${c}_yolo26n_s$s/weights/best.pt
    [ -f "$w" ] || { echo "missing $w"; exit 1; }
    P+=(--pred ${c}_s$s=$w)
  done
done
E1=$L/data/eval/labels/export_countable.json; E2=$L/data/eval/labels/export_cam2.json
for cam in 1 2; do
  [ $cam = 1 ] && GT=$E1 || GT=$E2
  out=data/eval/results_final_abl4000_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-final-abl4000-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  Q=(); for spec in "${P[@]}"; do [ "$spec" = --pred ] && continue; n=${spec%%=*}; Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_abl4000_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-final-abl4000-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
done
O=$WORK_ROOT/logs/eval_runs/oi_eval_test300_final_abl4000
[ -f $O/report.md ] || step eval_oi sh -c "$PY eval/evaluate.py --drop-dataset --gt $WORK_ROOT/datasets/oi_eval_test300/gt.json --out $O --dataset-name oi-test300-final-abl4000 ${P[*]} > $LOG/eval_oi.log 2>&1"
C=(); for c in no_look no_layout no_swing no_blur no_bikes; do C+=(--compare abl4000_$c:p9_4000); done
for cam in 1 2; do
  [ $cam = 1 ] && GT=$E1 || GT=$E2
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    out=data/eval/results_final_abl4000_cam${cam}_$sub
    [ -f $L/$out/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds data/eval/results_final_abl4000_cam${cam}_full/preds --report $out/report.md ${C[*]} --out $out/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
  done
done
echo "done $(date)" > $LOG/final_ablation_4000_eval.done
