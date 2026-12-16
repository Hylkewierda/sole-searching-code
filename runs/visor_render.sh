#!/usr/bin/env bash
# Privacy-visor variant of p9_crowd (configs/ablation/p9_crowd_visor.yaml): the same scenes as p9_crowd
# (person_dog_v1/crowd, scenes 0-1999 = images 000000-003999), with a small roof above the lens that hides
# everything above shoe/lower-trouser height. 2000 scenes (4000 images), two lanes of 1000 scenes. After both lanes:
# scripts/head_in_view.py on the result. WORK_ROOT ~/lowview-work (same assets as person_dog_v1/crowd).
# Usage: runs/visor_render.sh <lane 0|1>
set -u
LANE=${1:?lane}
export WORK_ROOT=$HOME/lowview-work
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
CFG=configs/ablation/p9_crowd_visor.yaml; OUT=visor_v1/crowd_visor
LOG=$WORK_ROOT/logs/visor; mkdir -p "$LOG"; rm -f "$LOG/lane$LANE.done" "$LOG/lane$LANE.failed"
echo "lane $LANE commit $(git rev-parse --short HEAD) start $(date)"
start=$((1000 * LANE))
for first in $(seq $start 100 $((start + 900))); do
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
