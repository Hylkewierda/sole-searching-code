#!/bin/bash
# Testing of DV1 v2 (runs/v2_dv1.sh on ws6) on the Mac, on the test sets that are already labelled:
# camera 1, camera 2, camera 2 later days, camera 2b, and since 19 Nov the four new ones (2c, store entrance/exit,
# Roeterseiland; full only, see subs_of). Restartable: weights and predictions that exist are skipped, so it can run
# while ws6 is still training; curves are recomputed each time (sizes without predictions are left out).
# Per test set, full and countable shoes: mAP50 per source and size with a bootstrap interval (curve.csv), and a
# bootstrap of renders against each other source at the same size (bootstrap.csv, only when all runs exist).
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
REPO=$(pwd)
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
LOG=$WORK_ROOT/logs/v2_dv1_eval; mkdir -p "$LOG"
SRCS="renders fs oi real_cam1 real_cam2 real_cam2b"
SIZES="500 1000 2000 4000"
# test sets; CAMS="2c ingang uitgang roeters" runs only the new ones (the plot always shows all that exist)
CAMS=${CAMS:-"1 2 2later 2b 2c ingang uitgang roeters crowd"}
echo "commit $(git rev-parse --short HEAD) start $(date)"

# 1. weights of finished runs from ws6
W=()
for src in $SRCS; do for N in $SIZES; do for s in 0 1 2 3 4; do
  r=v2dv1_${src}_${N}_yolo26n_s$s
  if [ ! -f $M/$r/weights/best.pt ]; then
    ssh ws6 "awk 'END{exit !(NR>=51)}' lowview-work/models/runs/$r/results.csv" 2>/dev/null || continue
    mkdir -p $M/$r/weights
    rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ 2>/dev/null
    rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ 2>/dev/null || { rm -rf $M/$r; continue; }
  fi
  W+=(dv1_${N}_${src}_s$s=$M/$r/weights/best.pt)
done; done; done
echo "$(date '+%m-%d %H:%M') ${#W[@]} finished runs"

gt_of() { case $1 in 1) echo $L/data/eval/labels/export_countable.json;; 2) echo $L/data/eval/labels/export_cam2.json;;
  2later) echo $L/data/eval/labels/export_cam2later.json;; 2b) echo $L/data/eval/labels/export_cam2b.json;;
  2c|ingang|uitgang|roeters|crowd) echo $L/data/eval/labels/export_$1.json;; esac; }
# the four new test sets (labelled 19 Nov in project 9, label_config.xml) have boxes only, no visibility or
# recognisability, so "countable" equals "full" there and is not computed
subs_of() { case $1 in 2c|ingang|uitgang|roeters|crowd) echo full;; *) echo full countable;; esac; }
for cam in $CAMS; do
  GT=$(gt_of $cam)
  R=data/eval/results_v2_dv1_cam$cam
  (cd $L && $REPO/$PY $REPO/eval/predict_runs.py --gt $GT --doc-root data --preds $R/preds --weights "${W[@]}") \
    >> $LOG/predict_cam$cam.log 2>&1 || { echo "predict cam$cam FAILED"; continue; }
  echo "$(date '+%m-%d %H:%M') predicted cam$cam"
  for sub in $(subs_of $cam); do
    F=""; [ $sub = countable ] && F=--countable
    mkdir -p $L/${R}_$sub; S=(); for src in $SRCS; do S+=(--series "$src=dv1_{n}_$src"); done
    (cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $R/preds \
      "${S[@]}" --x $SIZES --out ${R}_$sub/curve.csv) > $LOG/curve_cam${cam}_$sub.log 2>&1 \
      && echo "$(date '+%m-%d %H:%M') curve cam$cam $sub" || echo "curve cam$cam $sub FAILED"
  done
done
title_of() { case $1 in 1) echo "Camera 1";; 2) echo "Camera 2";; 2later) echo "Camera 2, later days";;
  2b) echo "Camera 2b";; 2c) echo "Camera 2c";; ingang) echo "Store entrance";; uitgang) echo "Store exit";;
  roeters) echo "Roeterseiland";; crowd) echo "Crowded passages";; esac; }
for sub in full countable; do
  P=(); T=()
  for cam in 1 2 2later 2b 2c ingang uitgang roeters crowd; do
    f=$L/data/eval/results_v2_dv1_cam${cam}_$sub/curve.csv; [ -f $f ] || continue; P+=($f); T+=("$(title_of $cam)")
  done
  $PY eval/curve_map.py --plot "${P[@]}" --titles "${T[@]}" --xlabel "training images" \
    --png $L/data/eval/v2_dv1_$sub.png > $LOG/plot_$sub.log 2>&1 && echo "$(date '+%m-%d %H:%M') plot $sub"
done
echo "$(date '+%m-%d %H:%M') done"
