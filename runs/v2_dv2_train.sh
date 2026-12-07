#!/usr/bin/env bash
# Training half of DV2 v2 (17 Nov 2026), split off runs/v2_dv2.sh: trains a new variant as soon as
# runs/v2_dv2_render.sh has written logs/v2_dv2/render_<c>.done (skips it on render_<c>.failed); while no new variant
# is ready it trains the old variants on their existing renders; then the validation pools. Same runs, names and choice rule as v2_dv2.sh, so
# runs finished by v2_dv2.sh are skipped. First waits for any v2abl training still running (left over from the switch
# from v2_dv2.sh). Run inside tmux on ws6.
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
echo "commit $(git rev-parse --short HEAD) train start $(date); val: $(wc -l < "$VAL") images"

while pgrep -f "train_yolo.py .*--name v2abl_" > /dev/null; do sleep 60; done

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

# greedy: train the first variant that is ready (new ones in order once rendered, the old ones fill the gaps while
# the renderer is busy)
pending=" $NEW $OLD "
while [ -n "${pending// /}" ]; do
  picked=""
  for c in $pending; do
    if [[ " $OLD " == *" $c "* ]]; then
      n=$(ls "$WORK_ROOT/renders/ablation_4000/$c/images" 2>/dev/null | wc -l)
      [ "$n" -eq 4000 ] && { picked=$c; break; }
      echo "$(date '+%m-%d %H:%M') $c has $n images: skipping"; pending=${pending/ $c / }; continue
    fi
    [ -f "$LOG/render_$c.failed" ] && { echo "$(date '+%m-%d %H:%M') render of $c failed: skipping"; pending=${pending/ $c / }; continue; }
    [ -f "$LOG/render_$c.done" ] && { picked=$c; break; }
  done
  [ -z "$picked" ] && { sleep 120; continue; }
  train_all "$picked"
  pending=${pending/ $picked / }
done
$PY eval/val_pools.py --pools "$POOLS/cam1_val" "$POOLS/cam2_val" "$POOLS/cam2b_val" \
  --runs "$WORK_ROOT"/models/runs/v2abl_*_yolo26n_s* --device 0 \
  --out "$LOG/val_pools.csv" > "$LOG/val_pools.log" 2>&1 && echo "$(date '+%m-%d %H:%M') val_pools ok"
echo "done $(date)" > "$LOG/v2_dv2.done"
