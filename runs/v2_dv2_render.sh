#!/usr/bin/env bash
# Rendering half of DV2 v2 (17 Nov 2026), split off runs/v2_dv2.sh so the next variant renders while the previous one
# trains (runs/v2_dv2_train.sh). Same renders as v2_dv2.sh: scenes 0-1999, 2 poses each, blocks of 100 scenes,
# configs/ablation/p9_<c>.yaml. Finished blocks are skipped. Per variant it writes logs/v2_dv2/render_<c>.done (4000
# images) or render_<c>.failed, which the training half waits for. Run inside tmux on ws6.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
LOG=$WORK_ROOT/logs/v2_dv2; mkdir -p "$LOG"
NEW=${NEW:-"fixed_camera one_shoe fixed_lighting fixed_floor no_distractors closed_only no_noise"}
echo "commit $(git rev-parse --short HEAD) render start $(date)"

for c in $NEW; do
  [ -f "$LOG/render_$c.done" ] && continue
  rm -f "$LOG/render_$c.failed"
  OUT=ablation_4000/$c
  ok=1
  for first in $(seq 0 100 1900); do
    last_img=$(printf "%06d" $(( 2 * (first + 99) + 1 )))
    [ -f "$WORK_ROOT/renders/$OUT/images/$last_img.jpg" ] && [ -f "$WORK_ROOT/renders/$OUT/labels/$last_img.txt" ] && continue
    echo "$(date '+%m-%d %H:%M') render $c block $first"
    bproc generator/scene_v1.py configs/ablation/p9_$c.yaml "$OUT" --first-scene "$first" --num-scenes 100 \
      > "$LOG/render_${c}_$(printf %04d "$first").log" 2>&1 \
      || { echo "$(date '+%m-%d %H:%M') render $c block $first FAILED: skipping $c"; ok=0; break; }
  done
  n=$(ls "$WORK_ROOT/renders/$OUT/images" 2>/dev/null | wc -l)
  if [ $ok -eq 1 ] && [ "$n" -eq 4000 ]; then
    echo "$(date '+%m-%d %H:%M') rendered $c: $n images"; date > "$LOG/render_$c.done"
  else
    echo "$(date '+%m-%d %H:%M') $c not complete ($n images)"; date > "$LOG/render_$c.failed"
  fi
done
echo "render done $(date)"
