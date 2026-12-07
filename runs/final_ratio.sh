#!/usr/bin/env bash
# Sub-question 3a on the workstation, 1 Nov 2026: which share of renders works best at a fixed training-set
# size? N = 1000 images (the largest size at which every ratio uses only real pool frames, no augmentation; the
# camera-1 pool has 988 frames), renders share 0 / 20 / 50 / 80 / 100%, per camera (real frames and best.pt
# validation of camera 1 or camera 2), 5 seeds, chosen like the final runs.
# Renders are the first N images of v1_p9_10000 (scenes seeded by index, so 200 in 500 in 800 in 1000), real
# frames the first k of the pool in draw order (nested), so the ratios differ only in the share.
# Reused, not retrained: 0% = final_mix_{oct,cam2}_real1000 (runs/final_mixing.sh); 100% for camera 1 =
# final_p9_1000 (runs/final_p9_scaling.sh, best.pt on camera-1 validation). New: 100% chosen on camera-2
# validation, and 20 / 50 / 80% for both cameras: 35 runs, about 7 min each.
# 2 Nov: shares 10 and 90% added (100:900 and 900:100, both cameras, 5 seeds: 20 runs) to see where the drop
# between 80 and 100% starts and whether a small share of renders already helps; finished runs are skipped.
# Finished sets and runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
R=$WORK_ROOT/renders
LOG=$WORK_ROOT/logs/final_ratio; mkdir -p "$LOG"
for cam in 1 2; do [ -f "$D/val_cam$cam/val_list_linux.txt" ] || { echo "missing val_cam$cam list"; exit 1; }; done
[ "$(ls "$R/v1_p9_10000/images" | wc -l)" -eq 10000 ] || { echo "v1_p9_10000 incomplete"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"

subset() {   # first $1 images of v1_p9_10000 as hard links (as in runs/final_p9_scaling.sh)
  local out=$R/v1_p9_$1 i stem
  [ -f "$out/subset.done" ] && return
  mkdir -p "$out/images" "$out/labels" "$out/meta"
  for i in $(seq 0 $(( $1 - 1 ))); do
    stem=$(printf "%06d" "$i")
    ln -f "$R/v1_p9_10000/images/$stem.jpg" "$out/images/" && ln -f "$R/v1_p9_10000/meta/$stem.json" "$out/meta/" || return 1
    [ ! -f "$R/v1_p9_10000/labels/$stem.txt" ] || ln -f "$R/v1_p9_10000/labels/$stem.txt" "$out/labels/" || return 1
  done
  echo "first $1 images of v1_p9_10000 (scenes 0-$(( $1 / 2 - 1 )))" > "$out/subset.done"
  echo "$(date '+%m-%d %H:%M') subset v1_p9_$1"
}
train() {   # name, data, validation camera
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed $s --epochs 50 --val-list "$D/val_cam$3/val_list_linux.txt" \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}
pool() { [ "$1" = 1 ] && echo "$D/pool_oct6_9/woonkamer" || echo "$D/pool_cam2/haven-test"; }

for n in 100 200 500 800 900 1000; do subset $n || { echo "subset $n FAILED"; exit 1; }; done
RATIOS="100:900 200:800 500:500 800:200 900:100"   # renders:real
for cam in 1 2; do for rr in $RATIOS; do
  syn=${rr%%:*}; real=${rr##*:}; name=p9_${syn}_cam${cam}_real$real
  [ -f "$D/train_sets/$name/info.json" ] || $PY train/build_train_set_files.py --name "$name" --synthetic "v1_p9_$syn" \
      --pool "$(pool $cam)" --real "$real" >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $name"; exit 1; }
done; done
for s in 0 1 2 3 4; do
  train final_ratio_p9_1000_valcam2_yolo26n_s$s "v1_p9_1000" 2
  for cam in 1 2; do for rr in $RATIOS; do
    syn=${rr%%:*}; real=${rr##*:}
    train final_ratio_p9_${syn}_cam${cam}_real${real}_yolo26n_s$s "$D/train_sets/p9_${syn}_cam${cam}_real$real" $cam
  done; done
done
echo "done $(date)" > "$LOG/final_ratio.done"
