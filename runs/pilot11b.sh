#!/bin/bash
# Pilot 11b (Cycles blur, labels without blur, flatter swing foot) vs pilots 11 and 9: render 500 images, train 3 seeds with the
# model chosen on the real pool, evaluate on camera 1 (full set and countable shoes) and Open Images,
# with the pilot-9 runs of 8 Oct (pilot9sel_s0-2) as reference. Same WORK_ROOT/share handling as
# runs/ablation.sh; re-runnable (finished work is skipped).
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}                                   # real frames stay local (privacy)
VAL=$L/data/pool/pool_val_list.txt
GT=$L/data/eval/labels/export_countable.json                   # camera 1 test set with countable attributes
OUT=v1_pilot500_v11b
LOG=$WORK_ROOT/logs/pilot11b; mkdir -p $LOG
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift; if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
check() { test -w "$WORK_ROOT" || { echo "$(date '+%m-%d %H:%M') WORK_ROOT gone, stop"; exit 2; }; }
sync() { bash "$REPO/runs/sync_to_share.sh" "$@"; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
for first in $(seq 0 25 225); do
  check
  [ -f $WORK_ROOT/renders/$OUT/images/$(printf %06d $(( (first + 24) * 2 + 1 ))).jpg ] && continue
  bproc generator/scene_v1.py configs/v1_pilot11b.yaml $OUT --first-scene $first --num-scenes 25 >> $LOG/render.log 2>&1
done
echo "$(date '+%m-%d %H:%M') rendered: $(ls $WORK_ROOT/renders/$OUT/images | wc -l) images"
sync renders/$OUT logs/pilot11b
for s in 0 1 2; do
  check
  f=$WORK_ROOT/models/runs/pilot11b_yolo26n_s$s/results.csv
  [ -f $f ] && [ $(( $(wc -l < $f) - 1 )) -ge 50 ] && continue
  step "train s$s" sh -c "$PY train/train_yolo.py --data $OUT --name pilot11b_yolo26n_s$s --seed $s --epochs 50 --val-list $VAL --cache ram --device mps > $LOG/train_s$s.log 2>&1"
  sync models/runs/pilot11b_yolo26n_s$s logs/pilot11b
done
check
P=()
for s in 0 1 2; do P+=(--pred p11b_s$s=$WORK_ROOT/models/runs/pilot11b_yolo26n_s$s/weights/best.pt); done
for s in 0 1 2; do P+=(--pred p9_s$s=$L/data/eval/results_p9/preds/pilot9sel_s$s/predictions.json); done
for s in 0 1 2; do P+=(--pred p11_s$s=$L/data/eval/results_p11_full/preds/p11_s$s/predictions.json); done
step eval_cam1_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $GT --doc-root data --ignore-label foot --out data/eval/results_p11b_full --dataset-name lowview-cam1-p11b-full ${P[*]} > $LOG/eval_cam1_full.log 2>&1"
P2=()
for s in 0 1 2; do P2+=(--pred p11b_s$s=$L/data/eval/results_p11b_full/preds/p11b_s$s/predictions.json); done
for s in 0 1 2; do P2+=(--pred p9_s$s=$L/data/eval/results_p9/preds/pilot9sel_s$s/predictions.json); done
for s in 0 1 2; do P2+=(--pred p11_s$s=$L/data/eval/results_p11_full/preds/p11_s$s/predictions.json); done
step eval_cam1_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $GT --doc-root data --ignore-label foot --countable --out data/eval/results_p11b_countable --dataset-name lowview-cam1-p11b-countable ${P2[*]} > $LOG/eval_cam1_countable.log 2>&1"
P3=()
for s in 0 1 2; do P3+=(--pred p11b_s$s=$WORK_ROOT/models/runs/pilot11b_yolo26n_s$s/weights/best.pt); done
step eval_oi sh -c "$PY eval/evaluate.py --gt $WORK_ROOT/datasets/oi_eval_test300/gt.json --out $WORK_ROOT/logs/eval_runs/oi_eval_test300_p11b --dataset-name oi-test300-p11b ${P3[*]} > $LOG/eval_oi.log 2>&1"
echo "done $(date)" > $LOG/pilot11b.done
sync models/runs logs
