#!/usr/bin/env bash
# Sub-question 1 again with all real data (re-run 16 Nov 2026).
# Phase 1 kept pilot 9 as the generator, so the existing pilot-9 renders are reused (not rendered again).
# Sources x sizes, 5 seeds, 50 epochs, YOLO26n:
#   renders (pilot 9)          500 1000 2000 4000   renders/v1_p9_<N>
#   Flying Shoes               500 1000 2000 4000   train_sets/v2_fs_<N>: NEW backgrounds from the camera-1 train days
#                                                   (the old flying_shoes_* used the old pool, which held camera-1 test days)
#   Open Images footwear       500 1000 2000        train_sets/oi_footwear<N> (no larger set exists)
#   real camera 1              500 1000 2000 4000   pool_v2/cam1_train, first N in draw order (nested)
#   real camera 2              500 1000 2000        pool_v2/cam2_train (2252 frames in all)
#   real camera 2b             500 1000             pool_v2/cam2b_train (1673 frames in all)
# One selection rule for every source: best.pt on mAP50 over cam1_val + cam2_val (1000 frames, OWLv2 labels), as in
# the phase-1 pilots. Camera 2b and the blind cameras play no part in any choice. No test set is touched here;
# testing happens on the Mac once the new test sets are labelled.
# Order: by size, so the small sizes are complete first. Finished runs are skipped. Run inside tmux on ws6.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
T=$D/train_sets
POOLS=$D/pool_v2
LOG=$WORK_ROOT/logs/v2_dv1; mkdir -p "$LOG"
SEEDS=${SEEDS:-"0 1 2 3 4"}
VAL=$LOG/val_list.txt
: > "$VAL"
for p in cam1_val cam2_val; do ls -d "$POOLS/$p"/*/images/*.jpg >> "$VAL" || { echo "missing pool $p"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date); val: $(wc -l < "$VAL") images"

complete() {   # set folder, number of images
  [ -f "$1/info.json" ] && [ "$(ls "$1/images" 2>/dev/null | wc -l)" -eq "$2" ]
}
real_set() {   # camera, N -> builds train_sets/v2_<cam>_real<N> if missing
  local name=v2_${1}_real$2
  complete "$T/$name" "$2" && return
  [ -d "$T/$name" ] && rm -rf "$T/$name"   # half-built set from an interrupted run
  local pool; pool=$(ls -d "$POOLS/${1}_train"/*/meta | head -1); pool=${pool%/meta}
  $PY train/build_train_set_files.py --name "$name" --pool "$pool" --real "$2" >> "$LOG/build_sets.log" 2>&1 \
    || { echo "FAILED to build $name"; return 1; }
}
train() {   # run name, data
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed "$s" --epochs 50 --val-list "$VAL" \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}

for N in 500 1000 2000 4000; do
  srcs="renders fs real_cam1"
  [ $N -le 2000 ] && srcs="$srcs oi real_cam2"
  [ $N -le 1000 ] && srcs="$srcs real_cam2b"
  for src in $srcs; do
    case $src in real_*) real_set "${src#real_}" $N || continue;; esac
  done
  complete "$T/v2_fs_$N" $N || { echo "$(date '+%m-%d %H:%M') v2_fs_$N not there yet: Flying Shoes $N at the end"; srcs=${srcs/fs /}; }
  for s in $SEEDS; do
    for src in $srcs; do
      case $src in
        renders) data=v1_p9_$N;;
        fs) data=$T/v2_fs_$N;;
        oi) data=$T/oi_footwear$N;;
        real_*) data=$T/v2_${src#real_}_real$N;;
      esac
      train v2dv1_${src}_${N}_yolo26n_s$s "$data"
    done
  done
done
# Flying Shoes sizes that were not there yet (composed on the Mac, copied to the workstation)
for N in 500 1000 2000 4000; do
  until complete "$T/v2_fs_$N" $N; do echo "$(date '+%m-%d %H:%M') waiting for v2_fs_$N"; sleep 600; done
  for s in $SEEDS; do train v2dv1_fs_${N}_yolo26n_s$s "$T/v2_fs_$N"; done
done
$PY eval/val_pools.py --pools "$POOLS/cam1_val" "$POOLS/cam2_val" "$POOLS/cam2b_val" \
  --runs "$WORK_ROOT"/models/runs/v2dv1_*_yolo26n_s* --device 0 \
  --out "$LOG/val_pools.csv" > "$LOG/val_pools.log" 2>&1 && echo "$(date '+%m-%d %H:%M') val_pools ok"
echo "done $(date)" > "$LOG/v2_dv1.done"
