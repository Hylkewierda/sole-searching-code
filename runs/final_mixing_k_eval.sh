#!/bin/bash
# Evaluation of the extra points of sub-question 3b (runs/final_mixing_k.sh, trained on ws6, 3-4 Nov) on the Mac, so
# the mixing curve has k = 10, 20, 50, 100, 200, 500, 1000 on camera 1, camera 2 and camera 2b, all and countable
# shoes. The 70 new models are predicted into new folders (results_final_mixk_cam<c>_<subset>). Linked in next to them,
# not copied: k = 50, 200, 1000 and the renders alone (runs/final_eval.sh, runs/final_cam2b_eval.sh) and real-only
# 500 (rq1_500_realcam<c>, runs/final_rq1_eval.sh), so curve and bootstrap see every point.
# Bootstrap: renders + k real frames against the same k real frames alone, per camera and per k, and renders + 10, 20
# and 50 against the renders alone (bootstrap_renders.csv). Then one figure per subset (mixk_curve_<subset>.png). Steps
# that already have their output are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_mixing_k_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge 3 ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
NEW=()
for cam in 1 2; do
  [ $cam = 1 ] && r=oct || r=cam2
  for k in 10 20 100 500; do NEW+=(p9_4000_cam${cam}_real$k); done
  for k in 10 20 100; do NEW+=(${r}_real$k); done
done

# 1. weights from ws6, in one connection
LIST=$LOG/fetch_list.txt; : > $LIST
for n in "${NEW[@]}"; do for s in 0 1 2 3 4; do
  r=final_mix_${n}_yolo26n_s$s
  [ -f $M/$r/weights/best.pt ] || printf '%s\n' $r/results.csv $r/train_info.json $r/weights/best.pt >> $LIST
done; done
[ -s $LIST ] && { rsync -a --files-from=$LIST ws6:lowview-work/models/runs/ $M/ || { echo "could not fetch the weights"; exit 1; }; }
for n in "${NEW[@]}"; do for s in 0 1 2 3 4; do
  [ -f $M/final_mix_${n}_yolo26n_s$s/weights/best.pt ] || { echo "missing weights of $n s$s"; exit 1; }
done; done
echo "$(date '+%m-%d %H:%M') weights complete"

for cam in 1 2 2b; do
  case $cam in 1) GT=$L/data/eval/labels/export_countable.json;; 2) GT=$L/data/eval/labels/export_cam2.json;;
               2b) GT=$L/data/eval/labels/export_cam2b.json;; esac
  P=(); Q=()
  out=data/eval/results_final_mixk_cam${cam}_full
  for n in "${NEW[@]}"; do for s in 0 1 2 3 4; do
    P+=(--pred mix_${n}_s$s=$M/final_mix_${n}_yolo26n_s$s/weights/best.pt)
    Q+=(--pred mix_${n}_s$s=$L/$out/preds/mix_${n}_s$s/predictions.json)
  done; done
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-mixk-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  out2=data/eval/results_final_mixk_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-mixk-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
  for d in $L/data/eval/results_final_cam${cam}_full/preds/mix_* $L/data/eval/results_final_cam${cam}_full/preds/p9_4000_s*; do
    [ -e $L/$out/preds/$(basename $d) ] || ln -s $d $L/$out/preds/
  done
  for c in 1 2; do
    [ $c = 1 ] && r=oct || r=cam2
    for s in 0 1 2 3 4; do
      [ -e $L/$out/preds/mix_${r}_real500_s$s ] || ln -s $L/data/eval/results_final_rq1_cam${cam}_full/preds/rq1_500_realcam${c}_s$s $L/$out/preds/mix_${r}_real500_s$s
    done
  done
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    o=data/eval/results_final_mixk_cam${cam}_$sub
    [ -f $L/$o/curve.csv ] || step curve_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md --series 'renders + real camera 1=mix_p9_4000_cam1_real{n}' --series 'real camera 1 alone=mix_oct_real{n}' --series 'renders + real camera 2=mix_p9_4000_cam2_real{n}' --series 'real camera 2 alone=mix_cam2_real{n}' --hline 'renders alone=p9_4000' --x 10 20 50 100 200 500 1000 --out $o/curve.csv > $LOG/curve_cam${cam}_$sub.log 2>&1"
    C=()
    for c in 1 2; do
      [ $c = 1 ] && r=oct || r=cam2
      for k in 10 20 50 100 200 500 1000; do C+=(--compare mix_p9_4000_cam${c}_real$k:mix_${r}_real$k); done
    done
    [ -f $L/$o/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
    R=()
    for c in 1 2; do for k in 10 20 50; do R+=(--compare mix_p9_4000_cam${c}_real$k:p9_4000); done; done
    [ -f $L/$o/bootstrap_renders.csv ] || step bootr_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${R[*]} --out $o/bootstrap_renders.csv > $LOG/bootr_cam${cam}_$sub.log 2>&1"
  done
done
for sub in full countable; do
  step plot_$sub $PY eval/curve_map.py --plot $L/data/eval/results_final_mixk_cam{1,2,2b}_$sub/curve.csv \
    --titles "Camera 1" "Camera 2" "Camera 2, new angle" --xlabel "real frames in training" \
    --png $L/data/eval/mixk_curve_$sub.png
done
echo "done $(date)" > $LOG/final_mixing_k_eval.done; echo "$(date '+%m-%d %H:%M') done"
