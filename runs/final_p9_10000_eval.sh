#!/bin/bash
# Evaluation of the 10000-render scaling point (runs/final_p9_10000.sh, trained on ws6) on the Mac, where the test
# sets live: camera 1 and camera 2 (full and countable shoes), then a two-level bootstrap per set
# (eval/bootstrap_map.py) of each 10000-render condition against its 4000-render counterpart (final_p9_4000 and
# final_mix_p9_4000_cam*_real50, chosen and trained the same way). Datasets are dropped after each report
# (--drop-dataset), the Mac disk is nearly full. Steps that already have a report are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_p9_10000_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
MIN_FREE_GB=2
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge $MIN_FREE_GB ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free (need $MIN_FREE_GB)"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
P=()
for s in 0 1 2 3 4; do
  for c in p9_4000 p9_10000 mix_p9_4000_cam1_real50 mix_p9_10000_cam1_real50 mix_p9_4000_cam2_real50 mix_p9_10000_cam2_real50; do
    w=$M/final_${c}_yolo26n_s$s/weights/best.pt
    [ -f "$w" ] || { echo "missing $w"; exit 1; }
    P+=(--pred ${c}_s$s=$w)
  done
done
C=(--compare p9_10000:p9_4000 --compare mix_p9_10000_cam1_real50:mix_p9_4000_cam1_real50 --compare mix_p9_10000_cam2_real50:mix_p9_4000_cam2_real50)
E1=$L/data/eval/labels/export_countable.json; E2=$L/data/eval/labels/export_cam2.json
for cam in 1 2; do
  [ $cam = 1 ] && GT=$E1 || GT=$E2
  out=data/eval/results_final_p10000_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-final-p10000-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  Q=(); for spec in "${P[@]}"; do [ "$spec" = --pred ] && continue; n=${spec%%=*}; Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_p10000_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-final-p10000-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    o=data/eval/results_final_p10000_cam${cam}_$sub
    [ -f $L/$o/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds data/eval/results_final_p10000_cam${cam}_full/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
  done
done
echo "done $(date)" > $LOG/final_p9_10000_eval.done
