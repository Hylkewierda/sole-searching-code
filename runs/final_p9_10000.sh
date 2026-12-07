#!/usr/bin/env bash
# Scaling point at 10000 renders of the frozen generator (pilot 9), on the workstation, 27 Oct 2026.
# Why: from 500 to 4000 renders the gain was 0.00 on camera 1 and +0.05-0.07 on camera 2 (24-25 Oct); a third
# point shows whether more renders still help or whether the quality of the renders is what limits.
# Scenes are seeded by (seed, scene index), so scenes 0-1999 are exactly v1_p9_4000 (runs/render_p9_4000.sh):
# that set is copied and only scenes 2000-4999 (2 camera poses each) are rendered.
# Conditions (5 seeds, chosen like the final runs): renders alone (best.pt on camera-1 validation days, as
# runs/final_synth.sh) and renders + 50 real frames of camera 1 or camera 2 (best.pt on that camera's
# validation days, as runs/final_mixing.sh). The 4000-render counterparts already exist and are not retrained.
# Finished blocks and runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
R=$WORK_ROOT/renders
OUT=v1_p9_10000
LOG=$WORK_ROOT/logs/final_p9_10000; mkdir -p "$LOG"
for cam in 1 2; do [ -f "$D/val_cam$cam/val_list_linux.txt" ] || { echo "missing val_cam$cam list"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date)"
if [ ! -d "$R/$OUT/images" ]; then
  [ "$(ls "$R/v1_p9_4000/images" | wc -l)" -eq 4000 ] || { echo "v1_p9_4000 incomplete"; exit 1; }
  mkdir -p "$R/$OUT" && cp -r "$R/v1_p9_4000/images" "$R/v1_p9_4000/labels" "$R/v1_p9_4000/meta" "$R/v1_p9_4000"/run_*.json "$R/$OUT/" \
    || { echo "copy failed"; exit 1; }
  echo "$(date '+%m-%d %H:%M') copied scenes 0-1999 from v1_p9_4000"
fi
for first in $(seq 2000 100 4900); do
  last_img=$(printf "%06d" $(( 2 * (first + 99) + 1 )))
  [ -f "$R/$OUT/images/$last_img.jpg" ] && [ -f "$R/$OUT/labels/$last_img.txt" ] && continue
  echo "$(date '+%m-%d %H:%M') render block $first"
  bproc generator/scene_v1.py configs/v1_pilot9.yaml "$OUT" --first-scene "$first" --num-scenes 100 \
    > "$LOG/render_$(printf %04d "$first").log" 2>&1 || { echo "$(date '+%m-%d %H:%M') render block $first FAILED"; exit 1; }
done
n=$(ls "$R/$OUT/images" | wc -l)
[ "$n" -eq 10000 ] || { echo "$(date '+%m-%d %H:%M') $OUT has $n images, expected 10000"; exit 1; }
echo "$(date '+%m-%d %H:%M') rendered: $n images"
for cam in 1 2; do
  n=p9_10000_cam${cam}_real50
  pool=$D/pool_oct6_9/woonkamer; [ $cam = 2 ] && pool=$D/pool_cam2/haven-test
  [ -f "$D/train_sets/$n/info.json" ] || $PY train/build_train_set_files.py --name "$n" --synthetic "$OUT" \
      --pool "$pool" --real 50 >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $n"; exit 1; }
done
train() {   # name, data, validation camera
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed $s --epochs 50 --val-list "$D/val_cam$3/val_list_linux.txt" \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}
for s in 0 1 2 3 4; do
  train final_p9_10000_yolo26n_s$s "$OUT" 1
  for cam in 1 2; do train final_mix_p9_10000_cam${cam}_real50_yolo26n_s$s "$D/train_sets/p9_10000_cam${cam}_real50" $cam; done
done
echo "done $(date)" > "$LOG/final_p9_10000.done"
