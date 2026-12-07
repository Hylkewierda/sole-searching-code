#!/usr/bin/env bash
# The mixing experiment of sub-question 3 repeated on a public dataset (supervisor, 26 Oct 2026: "try your method
# also on an existing dataset", to separate the effect of the method from the effect of the own camera data).
# Data: Objectron shoes (baselines/build_objectron.py; one frame per video; pool and validation from different
# batches of the official train split, test = official test split). Conditions as runs/final_mixing.sh:
# 4000 renders of the frozen generator + k Objectron frames, and k Objectron frames alone, k = 50, 200, 1000,
# plus the renders alone; 5 seeds. best.pt on mAP50 on the Objectron validation frames (also for the renders
# alone, so all conditions are chosen on the same target). Waits until runs/final_ablation_4000.sh is done.
# Workstation (ws6), inside tmux; evaluation on the Mac (runs/objectron_eval.sh). Finished runs are skipped.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
O=$D/objectron_shoe
LOG=$WORK_ROOT/logs/objectron_mixing; mkdir -p "$LOG"
VAL=$O/val/val_list_linux.txt
[ -f "$VAL" ] || { echo "missing $VAL"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
for k in 50 200 1000; do
  for n in p9_4000_obj$k obj$k; do
    [ -f "$D/train_sets/$n/info.json" ] && continue
    if [ "$n" = obj$k ]; then a=(); else a=(--synthetic v1_p9_4000); fi
    $PY train/build_train_set_files.py --name "$n" "${a[@]}" --pool "$O/pool" --real $k >> "$LOG/build_sets.log" 2>&1 \
      || { echo "FAILED to build $n"; exit 1; }
  done
done
while [ ! -f "$WORK_ROOT/logs/final_ablation_4000/final_ablation_4000.done" ]; do sleep 300; done
echo "$(date '+%m-%d %H:%M') ablation done, start training"
for s in 0 1 2 3 4; do
  for data in v1_p9_4000 train_sets/p9_4000_obj50 train_sets/obj50 train_sets/p9_4000_obj200 train_sets/obj200 \
              train_sets/p9_4000_obj1000 train_sets/obj1000; do
    n=${data#train_sets/}; n=${n/v1_p9_4000/p9_4000}
    name=obj_${n}_yolo26n_s$s
    f=$WORK_ROOT/models/runs/$name/results.csv
    [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
    [ "$data" = v1_p9_4000 ] && arg=$data || arg=$D/$data
    echo "$(date '+%m-%d %H:%M') start $name"
    $PY train/train_yolo.py --data "$arg" --name "$name" --seed $s --epochs 50 --val-list "$VAL" \
      --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
  done
done
echo "done $(date)" > "$LOG/objectron_mixing.done"
