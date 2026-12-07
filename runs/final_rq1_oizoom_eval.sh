#!/bin/bash
# Evaluation of the zoomed Open Images baseline (runs/final_rq1_oizoom.sh, trained on ws6) on the Mac, as
# runs/final_rq1_oi_eval.sh: camera 1, 2 and 2b (all and countable shoes) and Open Images test300. Bootstraps of
# renders against zoomed Open Images and of plain against zoomed Open Images at N = 500 and 1000 (mAP50 and mAP50-95),
# with the renders and plain Open Images predictions copied next to the new ones.
# Steps that already have their output are skipped, so the script can be restarted.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_rq1_oizoom_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge 3 ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
SIZES="500 1000"

for n in $SIZES; do for s in 0 1 2 3 4; do
  r=final_rq1_oizoom${n}_yolo26n_s$s
  [ -f $M/$r/weights/best.pt ] && continue
  mkdir -p $M/$r/weights
  rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ \
    && rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ \
    || { echo "could not fetch $r (not trained yet?)"; exit 1; }
done; done
echo "$(date '+%m-%d %H:%M') weights complete"
P=(); for n in $SIZES; do for s in 0 1 2 3 4; do
  P+=(--pred rq1_${n}_oizoom_s$s=$M/final_rq1_oizoom${n}_yolo26n_s$s/weights/best.pt); done; done

for cam in 1 2 2b; do
  case $cam in 1) GT=$L/data/eval/labels/export_countable.json;; 2) GT=$L/data/eval/labels/export_cam2.json;;
               2b) GT=$L/data/eval/labels/export_cam2b.json;; esac
  out=data/eval/results_final_rq1oizoom_cam${cam}_full
  [ -f $L/$out/report.md ] || step eval_cam${cam}_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-rq1oizoom-cam${cam}-full ${P[*]} > $LOG/eval_cam${cam}_full.log 2>&1"
  for n in 500 1000; do for s in 0 1 2 3 4; do   # renders predictions next to the new ones, for the bootstrap
    for src in renders oi; do [ -d $L/$out/preds/rq1_${n}_${src}_s$s ] || cp -r $L/data/eval/results_final_rq1oi_cam${cam}_full/preds/rq1_${n}_${src}_s$s $L/$out/preds/; done; done; done
  Q=(); for d in $L/$out/preds/rq1_{500,1000}_*_s?; do Q+=(--pred $(basename $d)=$d/predictions.json); done
  out2=data/eval/results_final_rq1oizoom_cam${cam}_countable
  [ -f $L/$out2/report.md ] || step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-rq1oizoom-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
  [ -f $L/$out/report_all.md ] || step eval_cam${cam}_full_all sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out/all --dataset-name lowview-rq1oizoom-cam${cam}-full-all ${Q[*]} > $LOG/eval_cam${cam}_full_all.log 2>&1 && cp $L/$out/all/report.md $L/$out/report_all.md"
  for sub in full countable; do
    F=""; [ $sub = countable ] && F=--countable
    o=data/eval/results_final_rq1oizoom_cam${cam}_$sub; R=$o/report.md; [ $sub = full ] && R=$out/report_all.md
    C="--compare rq1_500_renders:rq1_500_oizoom --compare rq1_1000_renders:rq1_1000_oizoom --compare rq1_500_oizoom:rq1_500_oi --compare rq1_1000_oizoom:rq1_1000_oi"
    [ -f $L/$o/bootstrap.csv ] || step boot_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $R $C --out $o/bootstrap.csv > $LOG/boot_cam${cam}_$sub.log 2>&1"
    [ -f $L/$o/bootstrap_map5095.csv ] || step boot5095_cam${cam}_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --map5095 --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $R $C --out $o/bootstrap_map5095.csv > $LOG/boot5095_cam${cam}_$sub.log 2>&1"
  done
done
O=$WORK_ROOT/logs/eval_runs/oi_eval_test300_rq1oizoom
[ -f $O/report.md ] || step eval_oi sh -c "$PY eval/evaluate.py --drop-dataset --gt $WORK_ROOT/datasets/oi_eval_test300/gt.json --out $O --dataset-name oi-test300-rq1oizoom ${P[*]} > $LOG/eval_oi.log 2>&1"
echo "done $(date)" > $LOG/final_rq1_oizoom_eval.done; echo "$(date '+%m-%d %H:%M') done"
