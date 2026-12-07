#!/usr/bin/env bash
# Re-run phase 1 (16 Nov 2026): the generator pilots are judged again,
# now on the real validation days of more than one camera instead of camera 1 alone.
# Why: the pilots were tuned on camera 1, which may favour camera 1; the camera-1 validation pool was 500 frames.
# What: the existing 500-render sets of pilots 1, 3-9, 11, 11b, 11c and 12 (not rendered again), 5 seeds each,
# 50 epochs, best.pt on mAP50 on the merged validation pool (VAL_POOLS, OWLv2 labels at 0.205, days in
# splits_v2.json), then mAP50 per validation pool with eval/val_pools.py.
# No test set is touched. Blind cameras (2c, store entrance/exit, Roeterseiland) are never used here.
# All runs on ws6 (cuda): do not mix devices within this experiment. Finished runs are skipped. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
LOG=$WORK_ROOT/logs/v2_pilots; mkdir -p "$LOG"
POOLS=$WORK_ROOT/datasets/pool_v2
VAL_POOLS=${VAL_POOLS:-"cam1_val cam2_val"}          # camera 2b stays blind (test only)
SEEDS=${SEEDS:-"0 1 2 3 4"}
PILOTS=${PILOTS:-"p9:v1_pilot500_v9 p1:v1_pilot500 p3:v1_pilot500_v3 p4:v1_pilot500_v4 p5:v1_pilot500_v5 p6:v1_pilot500_v6 p7:v1_pilot500_v7 p8:v1_pilot500_v8 p11:v1_pilot500_v11 p11b:v1_pilot500_v11b p11c:v1_pilot500_v11c p12:v1_pilot500_v12"}
VAL=$LOG/val_list.txt
: > "$VAL"
for p in $VAL_POOLS; do ls -d "$POOLS/$p"/*/images/*.jpg >> "$VAL" || { echo "missing pool $p"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date); val pools: $VAL_POOLS ($(wc -l < "$VAL") images)"
for pd in $PILOTS; do
  p=${pd%%:*}; data=${pd#*:}
  n=$(ls "$WORK_ROOT/renders/$data/images" 2>/dev/null | wc -l)
  [ "$n" -ge 500 ] || { echo "$(date '+%m-%d %H:%M') skip $p: $data has $n images"; continue; }
  for s in $SEEDS; do
    name=pv2_${p}_yolo26n_s$s
    f=$WORK_ROOT/models/runs/$name/results.csv
    [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
    echo "$(date '+%m-%d %H:%M') start $name"
    $PY train/train_yolo.py --data "$data" --name "$name" --seed "$s" --epochs 50 --val-list "$VAL" \
      --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
  done
done
ALL_VAL=""; for p in cam1_val cam2_val; do ALL_VAL="$ALL_VAL $POOLS/$p"; done
$PY eval/val_pools.py --pools $ALL_VAL --runs "$WORK_ROOT"/models/runs/pv2_*_yolo26n_s* --device 0 \
  --out "$LOG/val_pools.csv" > "$LOG/val_pools.log" 2>&1 && echo "$(date '+%m-%d %H:%M') val_pools ok"
echo "done $(date)" > "$LOG/v2_pilots.done"
