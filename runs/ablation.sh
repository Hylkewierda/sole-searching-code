#!/bin/bash
# Leave-one-out ablation on pilot 9 (sub-question 2): 5 conditions x 3 seeds, model chosen on the
# real pool. Renders, runs and logs go to WORK_ROOT and are copied to the share (DATA_ROOT) after every
# block when it is reachable; re-runnable (finished work is skipped).
# Usage: bash runs/ablation.sh   (from the repository; needs the share mounted)
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
PY=baselines/.venv/bin/python
VAL=${LABELING:-../labeling}/data/pool/pool_val_list.txt   # real frames, stay local (privacy)
GT=${LABELING:-../labeling}/data/eval/labels/export.json    # camera 1 test set, local
LOG=$WORK_ROOT/logs/ablation; mkdir -p $LOG
CONDS="no_look no_layout no_swing no_blur no_bikes"
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift; if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
check() { test -w "$WORK_ROOT" || { echo "$(date '+%m-%d %H:%M') WORK_ROOT gone, stop"; exit 2; }; }
sync() { bash "$REPO/runs/sync_to_share.sh" "$@"; }   # to the share when reachable; never blocks a job
echo "commit $(git rev-parse --short HEAD) start $(date)"
for c in $CONDS; do
  for first in $(seq 0 25 225); do
    check
    [ -f $WORK_ROOT/renders/ablation/$c/images/$(printf %06d $(( (first + 24) * 2 + 1 ))).jpg ] && continue
    bproc generator/scene_v1.py configs/ablation/p9_$c.yaml ablation/$c --first-scene $first --num-scenes 25 >> $LOG/render_$c.log 2>&1
  done
  echo "$(date '+%m-%d %H:%M') rendered $c: $(ls $WORK_ROOT/renders/ablation/$c/images | wc -l) images"
  sync renders/ablation/$c logs/ablation
  for s in 0 1 2; do
    check
    f=$WORK_ROOT/models/runs/abl_${c}_yolo26n_s$s/results.csv
    [ -f $f ] && [ $(( $(wc -l < $f) - 1 )) -ge 50 ] && continue
    step "train $c s$s" sh -c "$PY train/train_yolo.py --data ablation/$c --name abl_${c}_yolo26n_s$s --seed $s --epochs 50 --val-list $VAL --cache ram --device mps > $LOG/train_${c}_s$s.log 2>&1"
    sync models/runs/abl_${c}_yolo26n_s$s logs/ablation
  done
done
check
P=()
for c in $CONDS; do for s in 0 1 2; do P+=(--pred ${c}_s$s=$WORK_ROOT/models/runs/abl_${c}_yolo26n_s$s/weights/best.pt); done; done
step eval_cam1 sh -c "cd ${LABELING:-../labeling} && $REPO/$PY $REPO/eval/evaluate.py --gt $GT --doc-root data --out data/eval/results_ablation --dataset-name lowview-cam1-ablation ${P[*]} > $LOG/eval_cam1.log 2>&1"
step eval_oi sh -c "$PY eval/evaluate.py --gt $WORK_ROOT/datasets/oi_eval_test300/gt.json --out $WORK_ROOT/logs/eval_runs/oi_eval_test300_ablation --dataset-name oi-test300-ablation ${P[*]} > $LOG/eval_oi.log 2>&1"
echo "done $(date)" > $LOG/ablation.done
sync models/runs logs
