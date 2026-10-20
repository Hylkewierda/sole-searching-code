#!/usr/bin/env bash
# Final training set: 4000 images of the frozen generator (tag generator-final, configs/v1_pilot9.yaml),
# scenes 0-1999 with 2 camera poses each. Scenes are seeded by (seed, scene index), so scenes 0-249 are
# the scenes of v1_pilot500_v9 and the 500-image set is a subset of this one (checked on ws6, 20 Oct 2026:
# identical labels). Rendered in blocks of 100 scenes, one Blender process per block, because a single
# Blender grows in memory over many scenes. Finished blocks are skipped, so the script can be restarted.
# Workstation (ws6): run inside tmux.
set -u
cd "$(dirname "$0")/.."
source env.sh >/dev/null || exit 1
OUT=v1_p9_4000
LOG=$DATA_ROOT/logs/render_p9_4000
mkdir -p "$LOG"
for first in $(seq 0 100 1900); do
  last_img=$(printf "%06d" $(( 2 * (first + 99) + 1 )))
  if [ -f "$DATA_ROOT/renders/$OUT/images/$last_img.jpg" ] && [ -f "$DATA_ROOT/renders/$OUT/labels/$last_img.txt" ]; then
    echo "$(date '+%F %T') block $first done, skipped"; continue
  fi
  echo "$(date '+%F %T') block $first start"
  bproc generator/scene_v1.py configs/v1_pilot9.yaml "$OUT" --first-scene "$first" --num-scenes 100 \
    > "$LOG/block_$(printf %04d "$first").log" 2>&1 || { echo "$(date '+%F %T') block $first FAILED"; exit 1; }
done
n=$(ls "$DATA_ROOT/renders/$OUT/images" | wc -l)
echo "$(date '+%F %T') all blocks done: $n images"
[ "$n" -eq 4000 ] && touch "$LOG/render.done"
