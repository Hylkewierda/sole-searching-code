#!/usr/bin/env bash
# Sub-question 2 again (re-run 17 Nov 2026): leave-one-out ablation of
# pilot 9 at 4000 renders, now with 12 factors instead of 5 and the same model choice as the new DV1.
#   new (rendered here, configs/ablation/p9_<c>.yaml of 17 Nov): fixed_camera one_shoe fixed_lighting fixed_floor
#       no_distractors closed_only no_noise
#   old (renders of 25 Oct reused from renders/ablation_4000/<c>): no_blur no_bikes no_look no_swing no_layout
# Reference: v2dv1_renders_4000_yolo26n_s0-4 (runs/v2_dv1.sh, same renders v1_p9_4000, same choice rule).
# Rendering as runs/final_ablation_4000.sh: scenes 0-1999, 2 poses each, blocks of 100 scenes, same seed and scene
# indices as v1_p9_4000. Training: YOLO26n, 50 epochs, 5 seeds, best.pt on mAP50 over cam1_val + cam2_val
# (OWLv2 labels), as DV1 v2. No test set is touched. Finished blocks and runs are skipped. Run inside tmux on ws6.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
POOLS=$WORK_ROOT/datasets/pool_v2
LOG=$WORK_ROOT/logs/v2_dv2; mkdir -p "$LOG"
SEEDS=${SEEDS:-"0 1 2 3 4"}
NEW=${NEW:-"fixed_camera one_shoe fixed_lighting fixed_floor no_distractors closed_only no_noise"}
OLD=${OLD:-"no_blur no_bikes no_look no_swing no_layout"}
VAL=$LOG/val_list.txt
: > "$VAL"
for p in cam1_val cam2_val; do ls -d "$POOLS/$p"/*/images/*.jpg >> "$VAL" || { echo "missing pool $p"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date); val: $(wc -l < "$VAL") images"

train_all() {   # condition
  for s in $SEEDS; do
    local name=v2abl_${1}_yolo26n_s$s f=$WORK_ROOT/models/runs/v2abl_${1}_yolo26n_s$s/results.csv
    [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
    echo "$(date '+%m-%d %H:%M') start $name"
    $PY train/train_yolo.py --data "ablation_4000/$1" --name "$name" --seed "$s" --epochs 50 --val-list "$VAL" \
      --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
  done
}

for c in $NEW; do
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
  [ $ok -eq 1 ] || continue
  n=$(ls "$WORK_ROOT/renders/$OUT/images" | wc -l)
  [ "$n" -eq 4000 ] || { echo "$(date '+%m-%d %H:%M') $c has $n images, expected 4000: skipping"; continue; }
  echo "$(date '+%m-%d %H:%M') rendered $c: $n images"
  train_all "$c"
done
for c in $OLD; do
  n=$(ls "$WORK_ROOT/renders/ablation_4000/$c/images" 2>/dev/null | wc -l)
  [ "$n" -eq 4000 ] || { echo "$(date '+%m-%d %H:%M') $c has $n images: skipping"; continue; }
  train_all "$c"
done
$PY eval/val_pools.py --pools "$POOLS/cam1_val" "$POOLS/cam2_val" "$POOLS/cam2b_val" \
  --runs "$WORK_ROOT"/models/runs/v2abl_*_yolo26n_s* --device 0 \
  --out "$LOG/val_pools.csv" > "$LOG/val_pools.log" 2>&1 && echo "$(date '+%m-%d %H:%M') val_pools ok"
echo "done $(date)" > "$LOG/v2_dv2.done"
