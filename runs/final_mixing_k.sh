#!/usr/bin/env bash
# Sub-question 3b, extra points on the workstation, 3 Nov 2026: 4000 renders + k real frames of one camera, and
# real-only k as reference, for k = 10, 20, 100, 500, so the main figure gets k = 10, 20, 50, 100, 200, 500, 1000 on a
# log axis. Same settings and run names as runs/final_mixing.sh (k = 50, 200, 1000). Real frames are the first k of
# the pool in draw order, so they are nested in the larger sets.
# Reused, not retrained: real-only 500 = final_rq1_{oct,cam2}_real500 (runs/final_rq1.sh).
# New: 40 mix runs of about 15 min and 30 real-only runs of a few minutes, about 11 h.
# train_yolo.py keeps 10% of the scenes out of training, also with --val-list, and every real frame is its own
# scene: k = 10 trains on 9 or 10 real frames, of which about half have shoes (n_train in train_info.json).
# The sets are built at once; training waits until runs/reid_v2_methods.sh is done. Seeds are the outer loop, so a
# run stopped early still has every k. Finished runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
LOG=$WORK_ROOT/logs/final_mixing_k; mkdir -p "$LOG"
for cam in 1 2; do [ -f "$D/val_cam$cam/val_list_linux.txt" ] || { echo "missing val_cam$cam list"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date)"
pool() { [ "$1" = 1 ] && echo "$D/pool_oct6_9/woonkamer" || echo "$D/pool_cam2/haven-test"; }
real_set() { [ "$1" = 1 ] && echo "oct_real$2" || echo "cam2_real$2"; }
for cam in 1 2; do for k in 10 20 100 500; do
  n=p9_4000_cam${cam}_real$k
  [ -f "$D/train_sets/$n/info.json" ] || $PY train/build_train_set_files.py --name "$n" --synthetic v1_p9_4000 \
      --pool "$(pool $cam)" --real $k >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $n"; exit 1; }
  r=$(real_set $cam $k)
  [ -f "$D/train_sets/$r/info.json" ] || $PY train/build_train_set_files.py --name "$r" --pool "$(pool $cam)" \
      --real $k >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $r"; exit 1; }
done; done
echo "$(date '+%m-%d %H:%M') sets ready"
while [ ! -f "$WORK_ROOT/logs/reid_v2_methods/reid_v2_methods.done" ]; do sleep 300; done
for s in 0 1 2 3 4; do for cam in 1 2; do for k in 10 20 100 500; do
  sets=p9_4000_cam${cam}_real$k; [ $k = 500 ] || sets="$sets $(real_set $cam $k)"
  for n in $sets; do
    name=final_mix_${n}_yolo26n_s$s
    f=$WORK_ROOT/models/runs/$name/results.csv
    [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
    echo "$(date '+%m-%d %H:%M') start $name"
    $PY train/train_yolo.py --data "$D/train_sets/$n" --name "$name" --seed $s --epochs 50 \
      --val-list "$D/val_cam$cam/val_list_linux.txt" --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
  done
done; done; done
echo "done $(date)" > "$LOG/final_mixing_k.done"
