#!/bin/bash
# Evaluation of sub-question 1 (runs/final_rq1.sh, trained on ws6) on the Mac: renders, Flying Shoes, real camera 1
# and real camera 2, at N = 500 and 1000, on camera 1, camera 2 and camera 2b, all and countable shoes.
# Condition names rq1_<N>_<source>, so eval/curve_map.py can put N on the x axis. Reused predictions: renders 500 =
# p9_500 (final evaluation), renders 1000 = p9_1000 (scaling evaluation), real 1000 = mix_oct_real1000 /
# mix_cam2_real1000 (final evaluation); the rest predicts from the weights fetched from ws6.
# Per test set: mAP50 per condition with interval (curve.csv) and a bootstrap of renders against each other source
# at the same N (eval/bootstrap_map.py). Steps that already have their output are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_rq1_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge 3 ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
NEW_NAMES=(rq1_500_fs rq1_500_realcam1 rq1_500_realcam2 rq1_1000_fs)
NEW_RUNS=(final_rq1_flying_shoes_500 final_rq1_oct_real500 final_rq1_cam2_real500 final_rq1_flying_shoes_1000)

# 1. weights from ws6
for i in "${!NEW_RUNS[@]}"; do for s in 0 1 2 3 4; do
  r=${NEW_RUNS[$i]}_yolo26n_s$s
  [ -f $M/$r/weights/best.pt ] && continue
  mkdir -p $M/$r/weights
  rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ \
    && rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ \
    || { echo "could not fetch $r (not trained yet?)"; exit 1; }
done; done
echo "$(date '+%m-%d %H:%M') weights complete"

old_src() {   # $1 = new name, $2 = test camera -> results folder, old condition name
  case $1 in
    rq1_500_renders) echo "results_final_cam$2_full p9_500";;
    rq1_1000_renders) echo "results_final_scaling_cam$2_full p9_1000";;
    rq1_1000_realcam1) echo "results_final_cam$2_full mix_oct_real1000";;
    rq1_1000_realcam2) echo "results_final_cam$2_full mix_cam2_real1000";;
  esac; }
OLD_NAMES="rq1_500_renders rq1_1000_renders rq1_1000_realcam1 rq1_1000_realcam2"
for cam in 1 2 2b; do
  case $cam in 1) GT=$L/data/eval/labels/export_countable.json;; 2) GT=$L/data/eval/labels/export_cam2.json;;
               2b) GT=$L/data/eval/labels/export_cam2b.json;; esac
  P=()
  for i in "${!NEW_NAMES[@]}"; do for s in 0 1 2 3 4; do
    P+=(--pred ${NEW_NAMES[$i]}_s$s=$M/${NEW_RUNS[$i]}_yolo26n_s$s/weights/best.pt); done; done
  for n in $OLD_NAMES; do read dir old <<< "$(old_src $n $cam)"; for s in 0 1 2 3 4; do
    f=$L/data/eval/$dir/preds/${old}_s$s/predictions.json
    [ -f $f ] || { echo "missing $f"; exit 1; }
    P+=(--pred ${n}_s$s=$f); done; done
  out=data/eval/results_final_rq1_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-rq1-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  # evaluate.py writes preds/ only for models it ran; put the reused predictions next to them under their new name
  for n in $OLD_NAMES; do read dir old <<< "$(old_src $n $cam)"; for s in 0 1 2 3 4; do
    [ -d $L/$out/preds/${n}_s$s ] || cp -r $L/data/eval/$dir/preds/${old}_s$s $L/$out/preds/${n}_s$s; done; done
  Q=(); for spec in "${P[@]}"; do [ "$spec" = --pred ] && continue; n=${spec%%=*}; Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_rq1_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-rq1-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    o=data/eval/results_final_rq1_cam${cam}_$sub
    [ -f $L/$o/curve.csv ] || step curve_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md --series 'renders=rq1_{n}_renders' --series 'Flying Shoes=rq1_{n}_fs' --series 'real frames of camera 1=rq1_{n}_realcam1' --series 'real frames of camera 2=rq1_{n}_realcam2' --x 500 1000 --out $o/curve.csv > $LOG/curve_cam${cam}_$sub.log 2>&1"
    C=(); for n in 500 1000; do for src in fs realcam1 realcam2; do C+=(--compare rq1_${n}_renders:rq1_${n}_$src); done; done
    [ -f $L/$o/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
  done
done
for sub in full countable; do
  step plot_$sub $PY eval/curve_map.py --plot $L/data/eval/results_final_rq1_cam{1,2,2b}_$sub/curve.csv \
    --titles "Camera 1" "Camera 2" "Camera 2, new angle" --xlabel "training images" --png $L/data/eval/rq1_$sub.png
done
echo "done $(date)" > $LOG/final_rq1_eval.done; echo "$(date '+%m-%d %H:%M') done"
