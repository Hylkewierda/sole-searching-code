#!/usr/bin/env bash
# Toward-camera variant of p9_crowd (configs/ablation/p9_crowd_toward.yaml): 70% of the people walk
# straight toward or away from the camera instead of across the view; everything else as p9_crowd.
# 3000 scenes (6000 images) from scene 300000, two lanes of 1500 scenes. After both lanes:
# scripts/head_in_view.py on the result. WORK_ROOT ~/lowview-work (same assets as person_dog_v1/crowd).
# Usage: runs/toward_render.sh <lane 0|1>
set -u
LANE=${1:?lane}
export WORK_ROOT=$HOME/lowview-work
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
CFG=configs/ablation/p9_crowd_toward.yaml; OUT=toward_v1/crowd_toward
LOG=$WORK_ROOT/logs/toward; mkdir -p "$LOG"; rm -f "$LOG/lane$LANE.done" "$LOG/lane$LANE.failed"
echo "lane $LANE commit $(git rev-parse --short HEAD) start $(date)"
start=$((300000 + 1500 * LANE))
for first in $(seq $start 100 $((start + 1400))); do
  last_img=$(printf "%06d" $(( 2 * (first + 99) + 1 )))
  for attempt in 1 2 3; do
    [ -f "$WORK_ROOT/renders/$OUT/labels_dog/$last_img.txt" ] && break
    echo "$(date "+%m-%d %H:%M") block $first (attempt $attempt)"
    bproc generator/scene_v1.py "$CFG" "$OUT" --first-scene "$first" --num-scenes 100 \
      > "$LOG/block_$first.log" 2>&1 || sleep 30
  done
  [ -f "$WORK_ROOT/renders/$OUT/labels_dog/$last_img.txt" ] || { echo "block $first FAILED"; date > "$LOG/lane$LANE.failed"; exit 1; }
done
date > "$LOG/lane$LANE.done"
echo "$(date "+%m-%d %H:%M") lane $LANE done: $(ls "$WORK_ROOT/renders/$OUT/images" | wc -l) images so far"
if [ -f "$LOG/lane0.done" ] && [ -f "$LOG/lane1.done" ]; then
  ~/lowview-synth/baselines/.venv/bin/python scripts/head_in_view.py "$WORK_ROOT/renders/$OUT" | tee "$LOG/head_in_view.txt"
fi
