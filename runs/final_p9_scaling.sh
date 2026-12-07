#!/usr/bin/env bash
# Scaling curve of the frozen generator (pilot 9) on a log scale, on the workstation, 30 Oct 2026.
# Why: the points 500, 4000 and 10000 were enough for the design decision (keep 4000, 28 Oct), but for a
# figure in the thesis the supervisor asked for 200, 500, 1000, 2000, 5000, 10000 and 20000 renders.
# Scenes are seeded by (seed, scene index), so every smaller set is the first N images of v1_p9_10000
# (2 camera poses per scene): 200, 1000, 2000 and 5000 are hard links to its first N images, not new renders.
# 500 stays v1_pilot500_v9 (same scenes, used by final_p9_500). Only 20000 needs new scenes (5000-9999).
# Conditions, 5 seeds, chosen like runs/final_p9_10000.sh: renders alone (best.pt on camera-1 validation days)
# and renders + 50 real frames of camera 1 or camera 2 (best.pt on that camera's validation days).
# Runs that already exist (p9_500, p9_4000, p9_10000 alone; 4000 and 10000 + 50 real) are not retrained.
# Order: renders alone at the small sizes first (fast, completes most of the curve), then the 20000 render,
# then 20000 alone, then the + 50 real conditions. Everything runs one after the other on the one GPU.
# Finished blocks, sets and runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
R=$WORK_ROOT/renders
LOG=$WORK_ROOT/logs/final_p9_scaling; mkdir -p "$LOG"
for cam in 1 2; do [ -f "$D/val_cam$cam/val_list_linux.txt" ] || { echo "missing val_cam$cam list"; exit 1; }; done
[ "$(ls "$R/v1_p9_10000/images" | wc -l)" -eq 10000 ] || { echo "v1_p9_10000 incomplete"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"

subset() {   # first $1 images of v1_p9_10000 as hard links (same disk, no extra space)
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
synth_of() { [ "$1" = 500 ] && echo v1_pilot500_v9 || echo "v1_p9_$1"; }

# 1. renders alone, small sizes
for n in 200 1000 2000 5000; do subset $n || { echo "subset $n FAILED"; exit 1; }; done
for s in 0 1 2 3 4; do for n in 200 1000 2000 5000; do train final_p9_${n}_yolo26n_s$s "v1_p9_$n" 1; done; done

# 2. render 20000: copy of v1_p9_10000 plus scenes 5000-9999
OUT=v1_p9_20000
if [ ! -d "$R/$OUT/images" ]; then
  mkdir -p "$R/$OUT" && cp -r "$R/v1_p9_10000/images" "$R/v1_p9_10000/labels" "$R/v1_p9_10000/meta" "$R/v1_p9_10000"/run_*.json "$R/$OUT/" \
    || { echo "copy failed"; exit 1; }
  echo "$(date '+%m-%d %H:%M') copied scenes 0-4999 from v1_p9_10000"
fi
for first in $(seq 5000 100 9900); do
  last_img=$(printf "%06d" $(( 2 * (first + 99) + 1 )))
  [ -f "$R/$OUT/images/$last_img.jpg" ] && [ -f "$R/$OUT/labels/$last_img.txt" ] && continue
  echo "$(date '+%m-%d %H:%M') render block $first"
  bproc generator/scene_v1.py configs/v1_pilot9.yaml "$OUT" --first-scene "$first" --num-scenes 100 \
    > "$LOG/render_$(printf %04d "$first").log" 2>&1 || { echo "$(date '+%m-%d %H:%M') render block $first FAILED"; exit 1; }
done
n=$(ls "$R/$OUT/images" | wc -l)
[ "$n" -eq 20000 ] || { echo "$(date '+%m-%d %H:%M') $OUT has $n images, expected 20000"; exit 1; }
echo "$(date '+%m-%d %H:%M') rendered: $n images"

# 3. renders alone, 20000
for s in 0 1 2 3 4; do train final_p9_20000_yolo26n_s$s "$OUT" 1; done

# 4. renders + 50 real frames of each camera, every size without such runs yet
SIZES="200 500 1000 2000 5000 20000"
for n in $SIZES; do for cam in 1 2; do
  name=p9_${n}_cam${cam}_real50
  pool=$D/pool_oct6_9/woonkamer; [ $cam = 2 ] && pool=$D/pool_cam2/haven-test
  [ -f "$D/train_sets/$name/info.json" ] || $PY train/build_train_set_files.py --name "$name" --synthetic "$(synth_of $n)" \
      --pool "$pool" --real 50 >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $name"; exit 1; }
done; done
for s in 0 1 2 3 4; do for n in $SIZES; do for cam in 1 2; do
  train final_mix_p9_${n}_cam${cam}_real50_yolo26n_s$s "$D/train_sets/p9_${n}_cam${cam}_real50" $cam
done; done; done
echo "done $(date)" > "$LOG/final_p9_scaling.done"
