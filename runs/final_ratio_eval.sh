#!/bin/bash
# Evaluation of sub-question 3a (runs/final_ratio.sh, trained on ws6) on the Mac: renders share 0 / 20 / 50 / 80 /
# 100% at N = 1000, real frames of camera 1 or camera 2, on camera 1, camera 2 and camera 2b, all and countable
# shoes. Every condition gets a name with its share (ratio_cam<c>_r<share>), so eval/curve_map.py can draw the
# share on the x axis. Reused predictions: 0% = mix_oct_real1000 / mix_cam2_real1000 (final evaluation), 100% for
# camera 1 = p9_1000 (scaling evaluation); the rest predicts from the weights fetched from ws6.
# Per test set: a curve per camera series and a bootstrap of 20 and 80% against 50%, 50% against 0% and 100%
# against 50% (eval/bootstrap_map.py). Then one figure per subset. Steps that already have their output are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_ratio_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge 3 ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
# condition name -> ws6 run name (new) ; shares 20/50/80 per camera, 100 for camera 2
declare -a NEW_NAMES NEW_RUNS
for cam in 1 2; do for rr in 20:200:800 50:500:500 80:800:200; do
  IFS=: read share syn real <<< "$rr"
  NEW_NAMES+=(ratio_cam${cam}_r$share); NEW_RUNS+=(final_ratio_p9_${syn}_cam${cam}_real$real)
done; done
NEW_NAMES+=(ratio_cam2_r100); NEW_RUNS+=(final_ratio_p9_1000_valcam2)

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

# old predictions: name share -> (results folder, old condition name)
old_src() {   # $1 = new name, $2 = test camera
  case $1 in
    ratio_cam1_r0) echo "results_final_cam$2_full mix_oct_real1000";;
    ratio_cam2_r0) echo "results_final_cam$2_full mix_cam2_real1000";;
    ratio_cam1_r100) echo "results_final_scaling_cam$2_full p9_1000";;
  esac; }
OLD_NAMES="ratio_cam1_r0 ratio_cam2_r0 ratio_cam1_r100"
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
  out=data/eval/results_final_ratio_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-ratio-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  # evaluate.py writes preds/ only for models it ran; put the reused predictions next to them under their new name
  for n in $OLD_NAMES; do read dir old <<< "$(old_src $n $cam)"; for s in 0 1 2 3 4; do
    [ -d $L/$out/preds/${n}_s$s ] || cp -r $L/data/eval/$dir/preds/${old}_s$s $L/$out/preds/${n}_s$s; done; done
  Q=(); for spec in "${P[@]}"; do [ "$spec" = --pred ] && continue; n=${spec%%=*}; Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_ratio_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-ratio-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    o=data/eval/results_final_ratio_cam${cam}_$sub
    [ -f $L/$o/curve.csv ] || step curve_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md --series 'real frames of camera 1=ratio_cam1_r{n}' --series 'real frames of camera 2=ratio_cam2_r{n}' --x 0 20 50 80 100 --out $o/curve.csv > $LOG/curve_cam${cam}_$sub.log 2>&1"
    C=(); for c in 1 2; do C+=(--compare ratio_cam${c}_r20:ratio_cam${c}_r50 --compare ratio_cam${c}_r80:ratio_cam${c}_r50 --compare ratio_cam${c}_r50:ratio_cam${c}_r0 --compare ratio_cam${c}_r100:ratio_cam${c}_r50); done
    [ -f $L/$o/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
  done
done
for sub in full countable; do
  step plot_$sub $PY eval/curve_map.py --plot $L/data/eval/results_final_ratio_cam{1,2,2b}_$sub/curve.csv \
    --titles "Camera 1" "Camera 2" "Camera 2, new angle" --xlabel "share of renders in 1000 training images (%)" \
    --xscale linear --png $L/data/eval/ratio_curve_$sub.png
done
echo "done $(date)" > $LOG/final_ratio_eval.done; echo "$(date '+%m-%d %H:%M') done"
