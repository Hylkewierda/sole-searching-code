#!/usr/bin/env bash
# Sub-question 1 again, as final runs on the workstation, 2 Nov 2026: renders, Flying Shoes or real frames
# at equal size, now 5 seeds (19 Oct: 3 seeds on the Mac) and chosen like every other final run.
# N = 500 (as on 19 Oct) and N = 1000 (the largest size with only real pool frames; camera-1 pool has 988).
# Reused, not retrained: renders 500 = final_p9_500 (runs/final_synth.sh), renders 1000 = final_p9_1000
# (runs/final_p9_scaling.sh), real 1000 = final_mix_{oct,cam2}_real1000 (runs/final_mixing.sh).
# New: Flying Shoes 500 and 1000, real 500 of camera 1 and of camera 2: 20 runs, about 5-7 min each.
# Flying Shoes (compose_flying_shoes.py, seed 0) is composed on the Mac, because its
# backgrounds are empty camera-1 pool frames that stay local; flying_shoes_500 is the set of 6 Oct, and
# flying_shoes_1000 starts with the same 500 images (one sequential random stream). Copy both to
# WORK_ROOT/datasets/train_sets/ before or while this runs; the 1000 runs wait for their set.
# best.pt as in the final runs: renders and Flying Shoes on camera-1 validation, real frames on the
# validation day of their own camera. Real 500 = first 500 pool frames in draw order (nested in 1000).
# Finished runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
LOG=$WORK_ROOT/logs/final_rq1; mkdir -p "$LOG"
for cam in 1 2; do [ -f "$D/val_cam$cam/val_list_linux.txt" ] || { echo "missing val_cam$cam list"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date)"

complete() {   # set name, number of images
  [ -f "$D/train_sets/$1/info.json" ] && [ "$(ls "$D/train_sets/$1/images" | wc -l)" -eq "$2" ]
}
train() {   # name, data, validation camera, seed
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed $4 --epochs 50 --val-list "$D/val_cam$3/val_list_linux.txt" \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}

for r in oct_real500:pool_oct6_9/woonkamer cam2_real500:pool_cam2/haven-test; do
  n=${r%%:*}
  complete "$n" 500 || $PY train/build_train_set_files.py --name "$n" --pool "$D/${r##*:}" --real 500 \
      >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $n"; exit 1; }
done
complete flying_shoes_500 500 || { echo "flying_shoes_500 missing: copy it from the Mac first"; exit 1; }

for s in 0 1 2 3 4; do
  train final_rq1_flying_shoes_500_yolo26n_s$s "$D/train_sets/flying_shoes_500" 1 $s
  train final_rq1_oct_real500_yolo26n_s$s "$D/train_sets/oct_real500" 1 $s
  train final_rq1_cam2_real500_yolo26n_s$s "$D/train_sets/cam2_real500" 2 $s
done
until complete flying_shoes_1000 1000; do
  echo "$(date '+%m-%d %H:%M') waiting for flying_shoes_1000"; sleep 600
done
for s in 0 1 2 3 4; do
  train final_rq1_flying_shoes_1000_yolo26n_s$s "$D/train_sets/flying_shoes_1000" 1 $s
done
echo "done $(date)" > "$LOG/final_rq1.done"
