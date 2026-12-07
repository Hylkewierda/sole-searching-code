#!/usr/bin/env bash
# Sub-question 3a again (re-run, 21 Nov 2026): which share of renders
# works best at a fixed training-set size? N = 1000 images, renders share 10 / 20 / 50 / 80 / 90%, the rest real
# frames of one camera (cam1, cam2 or cam2b from pool_v2/<cam>_train, first k in draw order, nested), 5 seeds.
# Renders: the first n images of v1_p9_10000 (v1_p9_100 ... v1_p9_900, nested; made by runs/final_ratio.sh).
# The ends are reused from DV1 v2 (runs/v2_dv1.sh), not retrained: 0% = v2dv1_real_<cam>_1000, 100% = v2dv1_renders_1000.
# Same choice rule as DV1-DV3b v2: best.pt on mAP50 over cam1_val + cam2_val. 3 cameras x 5 shares x 5 seeds = 75 runs.
# No test set is touched here; testing on the Mac. Finished sets and runs are skipped. Run inside tmux on ws6.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
T=$D/train_sets
R=$WORK_ROOT/renders
POOLS=$D/pool_v2
LOG=$WORK_ROOT/logs/v2_dv3a; mkdir -p "$LOG"
SEEDS=${SEEDS:-"0 1 2 3 4"}
RATIOS="100:900 200:800 500:500 800:200 900:100"   # renders:real
VAL=$LOG/val_list.txt
: > "$VAL"
for p in cam1_val cam2_val; do ls -d "$POOLS/$p"/*/images/*.jpg >> "$VAL" || { echo "missing pool $p"; exit 1; }; done
for n in 100 200 500 800 900; do [ -f "$R/v1_p9_$n/subset.done" ] || { echo "missing renders v1_p9_$n"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date); val: $(wc -l < "$VAL") images"

complete() { [ -f "$1/info.json" ] && [ "$(ls "$1/images" 2>/dev/null | wc -l)" -eq 1000 ]; }
train() {   # run name, data, seed
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed "$3" --epochs 50 --val-list "$VAL" \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}

for cam in cam1 cam2 cam2b; do
  pool=$(ls -d "$POOLS/${cam}_train"/*/meta | head -1); pool=${pool%/meta}
  for rr in $RATIOS; do
    syn=${rr%%:*}; real=${rr##*:}; name=v2_p9_${syn}_${cam}_real$real
    complete "$T/$name" && continue
    [ -d "$T/$name" ] && rm -rf "$T/$name"
    $PY train/build_train_set_files.py --name "$name" --synthetic "v1_p9_$syn" --pool "$pool" --real "$real" \
      >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $name"; exit 1; }
    complete "$T/$name" || { echo "$name does not have 1000 images"; exit 1; }
  done
done
echo "$(date '+%m-%d %H:%M') train sets ok"

# seed-major order, so a first complete pass over all shares exists early
for s in $SEEDS; do for cam in cam1 cam2 cam2b; do for rr in $RATIOS; do
  syn=${rr%%:*}; real=${rr##*:}
  train v2dv3a_p9_${syn}_${cam}_real${real}_yolo26n_s$s "$T/v2_p9_${syn}_${cam}_real$real" $s
done; done; done
$PY eval/val_pools.py --pools "$POOLS/cam1_val" "$POOLS/cam2_val" "$POOLS/cam2b_val" \
  --runs "$WORK_ROOT"/models/runs/v2dv3a_*_yolo26n_s* --device 0 \
  --out "$LOG/val_pools.csv" > "$LOG/val_pools.log" 2>&1 && echo "$(date '+%m-%d %H:%M') val_pools ok"
echo "done $(date)" > "$LOG/v2_dv3a.done"
