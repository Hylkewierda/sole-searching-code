#!/bin/bash
# Evaluation of the scaling curve (runs/final_p9_scaling.sh, trained on ws6) on the Mac, where the test sets live:
# camera 1, camera 2 and camera 2 at its new angle (2b), all shoes and countable shoes. Sizes 200-20000 renders,
# renders alone and + 50 real frames of camera 1 or camera 2, 5 seeds each.
# Predictions that already exist are reused (p9_500, p9_4000 and their + 50 real from the final evaluation,
# p9_10000 and its + 50 real from the 10000-render evaluation); only the new models predict. Their weights are
# fetched from ws6 first (best.pt, results.csv, train_info.json). Per test set: a curve (eval/curve_map.py, mean
# mAP50 and two-level bootstrap interval per size) and a bootstrap of 20000 and 200 against 4000
# (eval/bootstrap_map.py). Then one figure per subset with a panel per test set.
# Datasets are dropped after each report (--drop-dataset). Steps that already have their output are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_p9_scaling_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
MIN_FREE_GB=3
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge $MIN_FREE_GB ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free (need $MIN_FREE_GB)"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
SIZES="200 500 1000 2000 4000 5000 10000 20000"
NEW=(); OLD=()   # condition names without seed
for n in $SIZES; do
  for c in p9_$n mix_p9_${n}_cam1_real50 mix_p9_${n}_cam2_real50; do
    case $n in 4000|10000) OLD+=($c);; 500) [ $c = p9_500 ] && OLD+=($c) || NEW+=($c);; *) NEW+=($c);; esac
  done
done
# old predictions per condition: the 10000-render evaluation for 10000, the final evaluation for the rest
old_dir() { case $1 in *10000*) echo results_final_p10000_cam$2_full;; *) echo results_final_cam$2_full;; esac; }

# 1. weights of the new models from ws6
for c in "${NEW[@]}"; do for s in 0 1 2 3 4; do
  r=final_${c}_yolo26n_s$s
  [ -f $M/$r/weights/best.pt ] && continue
  mkdir -p $M/$r/weights
  rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ \
    && rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ \
    || { echo "could not fetch $r (not trained yet?)"; exit 1; }
done; done
echo "$(date '+%m-%d %H:%M') weights complete"

for cam in 1 2 2b; do
  case $cam in 1) GT=$L/data/eval/labels/export_countable.json;; 2) GT=$L/data/eval/labels/export_cam2.json;;
               2b) GT=$L/data/eval/labels/export_cam2b.json;; esac
  P=()
  for c in "${NEW[@]}"; do for s in 0 1 2 3 4; do P+=(--pred ${c}_s$s=$M/final_${c}_yolo26n_s$s/weights/best.pt); done; done
  for c in "${OLD[@]}"; do for s in 0 1 2 3 4; do
    f=$L/data/eval/$(old_dir $c $cam)/preds/${c}_s$s/predictions.json
    [ -f $f ] || { echo "missing $f"; exit 1; }
    P+=(--pred ${c}_s$s=$f)
  done; done
  out=data/eval/results_final_scaling_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-scaling-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  # evaluate.py writes preds/ only for models it ran; copy the reused predictions next to them
  for c in "${OLD[@]}"; do for s in 0 1 2 3 4; do
    [ -d $L/$out/preds/${c}_s$s ] || cp -r $L/data/eval/$(old_dir $c $cam)/preds/${c}_s$s $L/$out/preds/; done; done
  Q=(); for spec in "${P[@]}"; do [ "$spec" = --pred ] && continue; n=${spec%%=*}; Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_scaling_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-scaling-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    o=data/eval/results_final_scaling_cam${cam}_$sub
    [ -f $L/$o/curve.csv ] || step curve_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md --series 'renders alone=p9_{n}' --series 'renders + 50 camera 1=mix_p9_{n}_cam1_real50' --series 'renders + 50 camera 2=mix_p9_{n}_cam2_real50' --x $SIZES --out $o/curve.csv > $LOG/curve_cam${cam}_$sub.log 2>&1"
    C=(); for p in p9 mix_p9_@_cam1_real50 mix_p9_@_cam2_real50; do
      [ $p = p9 ] && p=p9_@
      C+=(--compare ${p/@/20000}:${p/@/4000} --compare ${p/@/4000}:${p/@/200}); done
    [ -f $L/$o/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
  done
done
for sub in full countable; do
  step plot_$sub $PY eval/curve_map.py --plot $L/data/eval/results_final_scaling_cam{1,2,2b}_$sub/curve.csv \
    --titles "Camera 1" "Camera 2" "Camera 2, new angle" --xlabel "renders (log scale)" \
    --png $L/data/eval/scaling_curve_$sub.png
done
echo "done $(date)" > $LOG/final_p9_scaling_eval.done; echo "$(date '+%m-%d %H:%M') done"
