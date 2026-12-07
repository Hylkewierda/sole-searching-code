#!/usr/bin/env bash
# More points for the Objectron mixing experiment (runs/objectron_mixing.sh), 30 Oct 2026.
# Why: k = 50, 200, 1000 answered the question, but for a figure in the thesis the supervisor asked for ~10
# points on the k axis. Added: k = 10, 20, 100, 500 and the whole pool (1343 frames), so with the renders alone
# (k = 0) and the existing 50, 200, 1000 the curve has 9 points on a log scale. Same conditions as before:
# 4000 renders + k Objectron frames, and k Objectron frames alone; 5 seeds; best.pt on the Objectron
# validation frames. The pool frames are taken in draw order, so every smaller set is inside the larger ones.
# Waits until runs/final_p9_scaling.sh is done (one GPU). Workstation (ws6), inside tmux. Finished runs are skipped.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
O=$D/objectron_shoe
LOG=$WORK_ROOT/logs/objectron_mixing_curve; mkdir -p "$LOG"
VAL=$O/val/val_list_linux.txt
[ -f "$VAL" ] || { echo "missing $VAL"; exit 1; }
K="10 20 100 500 1343"
[ "$(ls "$O/pool/images" | wc -l)" -eq 1343 ] || { echo "pool is not 1343 frames"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
for k in $K; do
  for n in p9_4000_obj$k obj$k; do
    [ -f "$D/train_sets/$n/info.json" ] && continue
    if [ "$n" = obj$k ]; then a=(); else a=(--synthetic v1_p9_4000); fi
    $PY train/build_train_set_files.py --name "$n" "${a[@]}" --pool "$O/pool" --real $k >> "$LOG/build_sets.log" 2>&1 \
      || { echo "FAILED to build $n"; exit 1; }
  done
done
while [ ! -f "$WORK_ROOT/logs/final_p9_scaling/final_p9_scaling.done" ]; do sleep 300; done
echo "$(date '+%m-%d %H:%M') scaling run done, start training"
for s in 0 1 2 3 4; do
  for k in $K; do for n in p9_4000_obj$k obj$k; do
    name=obj_${n}_yolo26n_s$s
    f=$WORK_ROOT/models/runs/$name/results.csv
    [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
    echo "$(date '+%m-%d %H:%M') start $name"
    $PY train/train_yolo.py --data "$D/train_sets/$n" --name "$name" --seed $s --epochs 50 --val-list "$VAL" \
      --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
  done; done
done
echo "done $(date)" > "$LOG/objectron_mixing_curve.done"
