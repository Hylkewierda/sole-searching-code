#!/bin/bash
# Evaluation of the 10 and 90% renders shares of sub-question 3a (runs/final_ratio.sh, 2 Nov) on the Mac, next to
# the 0 / 20 / 50 / 80 / 100% of runs/final_ratio_eval.sh, whose results stay as they are. The 20 new models are
# predicted into new folders (results_final_ratio1090_cam<c>_<subset>); the predictions of the five old shares
# are copied in next to them, so the curve and the bootstrap see all seven shares.
# Bootstrap: 10 against 0% (does a small share already help?), 90 against 0% (can renders replace 90% of the real
# frames?), 90 against 80% and 100 against 90% (where does the drop start?). Then one figure per subset
# (ratio7_curve_<subset>.png). Steps that already have their output are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_ratio_1090_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge 3 ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
# condition name -> ws6 run name
declare -a NEW_NAMES NEW_RUNS
for cam in 1 2; do for rr in 10:100:900 90:900:100; do
  IFS=: read share syn real <<< "$rr"
  NEW_NAMES+=(ratio_cam${cam}_r$share); NEW_RUNS+=(final_ratio_p9_${syn}_cam${cam}_real$real)
done; done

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

for cam in 1 2 2b; do
  case $cam in 1) GT=$L/data/eval/labels/export_countable.json;; 2) GT=$L/data/eval/labels/export_cam2.json;;
               2b) GT=$L/data/eval/labels/export_cam2b.json;; esac
  P=()
  for i in "${!NEW_NAMES[@]}"; do for s in 0 1 2 3 4; do
    P+=(--pred ${NEW_NAMES[$i]}_s$s=$M/${NEW_RUNS[$i]}_yolo26n_s$s/weights/best.pt); done; done
  out=data/eval/results_final_ratio1090_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-ratio1090-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  Q=(); for spec in "${P[@]}"; do [ "$spec" = --pred ] && continue; n=${spec%%=*}; Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_ratio1090_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-ratio1090-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
  # the five old shares, copied from runs/final_ratio_eval.sh's folder (not moved)
  for d in $L/data/eval/results_final_ratio_cam${cam}_full/preds/ratio_cam*; do
    [ -d $L/$out/preds/$(basename $d) ] || cp -r $d $L/$out/preds/
  done
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    o=data/eval/results_final_ratio1090_cam${cam}_$sub
    [ -f $L/$o/curve.csv ] || step curve_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md --series 'real frames of camera 1=ratio_cam1_r{n}' --series 'real frames of camera 2=ratio_cam2_r{n}' --x 0 10 20 50 80 90 100 --out $o/curve.csv > $LOG/curve_cam${cam}_$sub.log 2>&1"
    C=(); for c in 1 2; do C+=(--compare ratio_cam${c}_r10:ratio_cam${c}_r0 --compare ratio_cam${c}_r90:ratio_cam${c}_r0 --compare ratio_cam${c}_r90:ratio_cam${c}_r80 --compare ratio_cam${c}_r100:ratio_cam${c}_r90); done
    [ -f $L/$o/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
  done
done
for sub in full countable; do
  step plot_$sub $PY eval/curve_map.py --plot $L/data/eval/results_final_ratio1090_cam{1,2,2b}_$sub/curve.csv \
    --titles "Camera 1" "Camera 2" "Camera 2, new angle" --xlabel "share of renders in 1000 training images (%)" \
    --xscale linear --png $L/data/eval/ratio7_curve_$sub.png
done
echo "done $(date)" > $LOG/final_ratio_1090_eval.done; echo "$(date '+%m-%d %H:%M') done"
