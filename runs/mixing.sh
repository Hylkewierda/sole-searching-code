#!/bin/bash
# Sub-question 3: pilot 9 synthetic + k real frames from days NOT in the test set (6-9 Oct), and
# real-only k as reference; k = 50, 200, 1000; 3 seeds; model chosen on the real pool.
# Real frames and the training sets with them stay local (privacy); renders, runs and logs on DATA_ROOT.
# Usage: bash runs/mixing.sh [--after-ablation]
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/mixing; mkdir -p $LOG
[ "$1" = "--after-ablation" ] && while [ ! -f $WORK_ROOT/logs/ablation/ablation.done ]; do sleep 60; done
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
VAL=$L/data/pool/pool_val_list.txt
POOL=$L/data/pool_oct6_9
GT=$L/data/eval/labels/export.json
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift; if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
check() { test -w "$WORK_ROOT" || { echo "$(date '+%m-%d %H:%M') WORK_ROOT gone, stop"; exit 2; }; }
sync() { bash "$REPO/runs/sync_to_share.sh" "$@"; }   # to the share when reachable; never blocks a job
echo "commit $(git rev-parse --short HEAD) start $(date)"
check
[ -f $POOL/owlv2/predictions.json ] || step owlv2_pool sh -c "$PY baselines/predict_owlv2.py --images $POOL/woonkamer/images --out $POOL/owlv2 > $LOG/owlv2_pool.log 2>&1"
[ -d $POOL/woonkamer/labels ] || step pseudo_label sh -c "cd $L && .venv/bin/python build_real_pool.py --pool-dir data/pool_oct6_9 --pseudo-label data/pool_oct6_9/owlv2/predictions.json --conf 0.205"
for k in 50 200 1000; do
  rm -rf $L/data/train_sets/p9_oct_real$k $L/data/train_sets/oct_real$k
  step "set p9_real$k" sh -c "cd $L && .venv/bin/python build_train_sets.py --name p9_oct_real$k --synthetic $WORK_ROOT/renders/v1_pilot500_v9 --real $k --pool $POOL/woonkamer"
  step "set real$k" sh -c "cd $L && .venv/bin/python build_train_sets.py --name oct_real$k --real $k --pool $POOL/woonkamer"
done
for s in 0 1 2; do for k in 50 200 1000; do for n in p9_oct_real$k oct_real$k; do
  check
  f=$WORK_ROOT/models/runs/mix_${n}_yolo26n_s$s/results.csv
  [ -f $f ] && [ $(( $(wc -l < $f) - 1 )) -ge 50 ] && continue
  step "train $n s$s" sh -c "$PY train/train_yolo.py --data $L/data/train_sets/$n --name mix_${n}_yolo26n_s$s --seed $s --epochs 50 --val-list $VAL --cache ram --device mps > $LOG/train_${n}_s$s.log 2>&1"
  sync models/runs/mix_${n}_yolo26n_s$s logs/mixing
done; done; done
check
P=()
for s in 0 1 2; do for k in 50 200 1000; do for n in p9_oct_real$k oct_real$k; do P+=(--pred ${n}_s$s=$WORK_ROOT/models/runs/mix_${n}_yolo26n_s$s/weights/best.pt); done; done; done
step eval_cam1 sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt $GT --doc-root data --out data/eval/results_mixing --dataset-name lowview-cam1-mixing ${P[*]} > $LOG/eval_cam1.log 2>&1"
step eval_oi sh -c "$PY eval/evaluate.py --gt $WORK_ROOT/datasets/oi_eval_test300/gt.json --out $WORK_ROOT/logs/eval_runs/oi_eval_test300_mixing --dataset-name oi-test300-mixing ${P[*]} > $LOG/eval_oi.log 2>&1"
echo "done $(date)" > $LOG/mixing.done
sync models/runs logs
