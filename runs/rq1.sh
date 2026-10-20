#!/bin/bash
# Sub-question 1 (gap measurement) at equal size N = 500: Blender scenes (pilot 9, runs of 8 Oct),
# Flying Shoes (500 rendered cutouts pasted onto empty camera-1 frames) and 500 real camera-1 frames
# (pool of 6-9 Oct, OWLv2 labels); 3 seeds, model chosen on the camera-1 pool. Evaluated on camera 1
# and camera 2 (full and countable) and Open Images. Training sets with real frames stay local.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/rq1; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
VAL=$L/data/pool/pool_val_list.txt
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift; if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
check() { test -w "$WORK_ROOT" || { echo "$(date '+%m-%d %H:%M') WORK_ROOT gone, stop"; exit 2; }; }
sync() { bash "$REPO/runs/sync_to_share.sh" "$@"; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
check
[ -d $L/data/train_sets/oct_real500 ] || step "set oct_real500" sh -c "cd $L && .venv/bin/python build_train_sets.py --name oct_real500 --real 500 --pool $L/data/pool_oct6_9/woonkamer"
for s in 0 1 2; do for n in flying_shoes_500 oct_real500; do
  check
  f=$WORK_ROOT/models/runs/rq1_${n}_yolo26n_s$s/results.csv
  [ -f $f ] && [ $(( $(wc -l < $f) - 1 )) -ge 50 ] && continue
  step "train $n s$s" sh -c "$PY train/train_yolo.py --data $L/data/train_sets/$n --name rq1_${n}_yolo26n_s$s --seed $s --epochs 50 --val-list $VAL --cache ram --device mps > $LOG/train_${n}_s$s.log 2>&1"
  sync models/runs/rq1_${n}_yolo26n_s$s logs/rq1
done; done
check
E1=$L/data/eval/labels/export_countable.json; E2=$L/data/eval/labels/export_cam2.json
P1=(); P2=(); P3=()
for s in 0 1 2; do
  for n in flying_shoes_500 oct_real500; do P3+=(--pred ${n}_s$s=$WORK_ROOT/models/runs/rq1_${n}_yolo26n_s$s/weights/best.pt); done
  P1+=(--pred p9_s$s=$L/data/eval/results_p9/preds/pilot9sel_s$s/predictions.json)
  P2+=(--pred p9_s$s=$L/data/eval/results_cam2_full/preds/p9_s$s/predictions.json)
done
step eval_cam1_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $E1 --doc-root data --ignore-label foot --out data/eval/results_rq1_cam1_full --dataset-name lowview-rq1-cam1-full ${P3[*]} ${P1[*]} > $LOG/eval_cam1_full.log 2>&1"
step eval_cam2_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $E2 --doc-root data --ignore-label foot --out data/eval/results_rq1_cam2_full --dataset-name lowview-rq1-cam2-full ${P3[*]} ${P2[*]} > $LOG/eval_cam2_full.log 2>&1"
for cam in 1 2; do
  Q=(); for s in 0 1 2; do for n in flying_shoes_500 oct_real500; do Q+=(--pred ${n}_s$s=$L/data/eval/results_rq1_cam${cam}_full/preds/${n}_s$s/predictions.json); done; done
  [ $cam = 1 ] && Q+=("${P1[@]}") && GT=$E1 || { Q+=("${P2[@]}"); GT=$E2; }
  step eval_cam${cam}_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $GT --doc-root data --ignore-label foot --countable --out data/eval/results_rq1_cam${cam}_countable --dataset-name lowview-rq1-cam${cam}-countable ${Q[*]} > $LOG/eval_cam${cam}_countable.log 2>&1"
done
step eval_oi sh -c "$PY eval/evaluate.py --gt $WORK_ROOT/datasets/oi_eval_test300/gt.json --out $WORK_ROOT/logs/eval_runs/oi_eval_test300_rq1 --dataset-name oi-test300-rq1 ${P3[*]} > $LOG/eval_oi.log 2>&1"
echo "done $(date)" > $LOG/rq1.done
sync models/runs logs
