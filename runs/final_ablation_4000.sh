#!/usr/bin/env bash
# Leave-one-out ablation on pilot 9 at 4000 renders (sub-question 2), on the workstation.
# Why: at 500 renders the seed spread of pilot 9 itself (mAP50 0.42-0.57 on camera 1) was larger than most
# single-factor effects, so only 2 of 20 differences had a bootstrap interval that excluded 0 (25 Oct 2026).
# At 4000 renders the spread is about half. Each condition renders scenes 0-1999 (2 camera poses each) with
# configs/ablation/p9_<condition>.yaml, the same seed and scene indices as v1_p9_4000 (runs/render_p9_4000.sh),
# so the reference final_p9_4000_yolo26n_s0-4 is not trained again. Training and model choice as in
# runs/final_synth.sh (50 epochs, best.pt on mAP50 on the camera-1 validation days 10-11 Oct, 5 seeds).
# Order: render one condition, train its 5 seeds, then the next condition, so results come in early.
# Assets are a local copy on ws6 (WORK_ROOT/assets, copied from the Mac on 25 Oct 2026), so nothing needs
# the share. Rendered in blocks of 100 scenes (one Blender per block, memory). Finished blocks and runs are
# skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
LOG=$WORK_ROOT/logs/final_ablation_4000; mkdir -p "$LOG"
VAL=$WORK_ROOT/datasets/val_cam1/val_list_linux.txt
[ -f "$VAL" ] || { echo "missing $VAL (made by runs/final_synth.sh)"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
for c in no_blur no_bikes no_look no_swing no_layout; do
  OUT=ablation_4000/$c
  for first in $(seq 0 100 1900); do
    last_img=$(printf "%06d" $(( 2 * (first + 99) + 1 )))
    [ -f "$WORK_ROOT/renders/$OUT/images/$last_img.jpg" ] && [ -f "$WORK_ROOT/renders/$OUT/labels/$last_img.txt" ] && continue
    echo "$(date '+%m-%d %H:%M') render $c block $first"
    bproc generator/scene_v1.py configs/ablation/p9_$c.yaml "$OUT" --first-scene "$first" --num-scenes 100 \
      > "$LOG/render_${c}_$(printf %04d "$first").log" 2>&1 || { echo "$(date '+%m-%d %H:%M') render $c block $first FAILED"; exit 1; }
  done
  n=$(ls "$WORK_ROOT/renders/$OUT/images" | wc -l)
  [ "$n" -eq 4000 ] || { echo "$(date '+%m-%d %H:%M') $c has $n images, expected 4000"; exit 1; }
  echo "$(date '+%m-%d %H:%M') rendered $c: $n images"
  for s in 0 1 2 3 4; do
    name=final_abl4000_${c}_yolo26n_s$s
    f=$WORK_ROOT/models/runs/$name/results.csv
    [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
    echo "$(date '+%m-%d %H:%M') start $name"
    $PY train/train_yolo.py --data "$OUT" --name "$name" --seed $s --epochs 50 --val-list "$VAL" \
      --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
  done
done
echo "done $(date)" > "$LOG/final_ablation_4000.done"
