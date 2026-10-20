#!/bin/bash
# Sub-question 3b at the second location: pilot 9 synthetic + k real frames of camera 2 (pool of
# 16-17 Oct, OWLv2 labels; test set is 13-15 Oct), and real-only k as reference; k = 50, 200, 1000;
# 3 seeds; model chosen on the camera-1 real pool, as in runs/mixing.sh (the camera-2 test location is
# never used for choosing). Evaluated on camera 2 (full, countable) and camera 1 (countable).
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/mixing_cam2; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
VAL=$L/data/pool/pool_val_list.txt
POOL=$L/data/pool_cam2/haven-test
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift; if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
check() { test -w "$WORK_ROOT" || { echo "$(date '+%m-%d %H:%M') WORK_ROOT gone, stop"; exit 2; }; }
sync() { bash "$REPO/runs/sync_to_share.sh" "$@"; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
check
for k in 50 200 1000; do
  rm -rf $L/data/train_sets/cam2_p9_real$k $L/data/train_sets/cam2_real$k
  step "set cam2_p9_real$k" sh -c "cd $L && .venv/bin/python build_train_sets.py --name cam2_p9_real$k --synthetic $WORK_ROOT/renders/v1_pilot500_v9 --real $k --pool $POOL"
  step "set cam2_real$k" sh -c "cd $L && .venv/bin/python build_train_sets.py --name cam2_real$k --real $k --pool $POOL"
done
for s in 0 1 2; do for k in 50 200 1000; do for n in cam2_p9_real$k cam2_real$k; do
  check
  f=$WORK_ROOT/models/runs/mix_${n}_yolo26n_s$s/results.csv
  [ -f $f ] && [ $(( $(wc -l < $f) - 1 )) -ge 50 ] && continue
  step "train $n s$s" sh -c "$PY train/train_yolo.py --data $L/data/train_sets/$n --name mix_${n}_yolo26n_s$s --seed $s --epochs 50 --val-list $VAL --cache ram --device mps > $LOG/train_${n}_s$s.log 2>&1"
  sync models/runs/mix_${n}_yolo26n_s$s logs/mixing_cam2
done; done; done
check
P=()
for s in 0 1 2; do for k in 50 200 1000; do for n in cam2_p9_real$k cam2_real$k; do P+=(--pred ${n}_s$s=$WORK_ROOT/models/runs/mix_${n}_yolo26n_s$s/weights/best.pt); done; done; done
step eval_cam2_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt data/eval/labels/export_cam2.json --doc-root data --ignore-label foot --out data/eval/results_mixcam2_cam2_full --dataset-name lowview-mixcam2-cam2-full ${P[*]} > $LOG/eval_cam2_full.log 2>&1"
Q=(); for a in "${P[@]}"; do if [[ $a == *=* ]]; then n=${a%%=*}; Q+=("$n=$L/data/eval/results_mixcam2_cam2_full/preds/$n/predictions.json"); else Q+=("$a"); fi; done
step eval_cam2_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt data/eval/labels/export_cam2.json --doc-root data --ignore-label foot --countable --out data/eval/results_mixcam2_cam2_countable --dataset-name lowview-mixcam2-cam2-countable ${Q[*]} > $LOG/eval_cam2_countable.log 2>&1"
step eval_cam1_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --gt data/eval/labels/export_countable.json --doc-root data --ignore-label foot --countable --out data/eval/results_mixcam2_cam1_countable --dataset-name lowview-mixcam2-cam1-countable ${P[*]} > $LOG/eval_cam1_countable.log 2>&1"
echo "done $(date)" > $LOG/mixing_cam2.done
sync models/runs logs
