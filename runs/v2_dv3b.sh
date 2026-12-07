#!/usr/bin/env bash
# Sub-question 3b again (re-run 17 Nov 2026): where is the ceiling?
# 4000 pilot-9 renders + k real frames against k real frames alone, now up to all real frames per camera
# (the old curve stopped at k = 1000 and used one camera pair).
#   camera 1:  k = 10 50 100 200 500 1000 2000 4000
#   camera 2:  k = 10 50 100 200 500 1000 2000        (2252 train frames)
#   camera 2b: k = 10 50 100 200 500 1000             (1673 train frames)
# Real frames: pool_v2/<cam>_train, first k in draw order (nested). k real alone for k >= 500 and renders alone
# (k = 0) come from runs/v2_dv1.sh (v2dv1_real_<cam>_<k>, v2dv1_renders_4000), so only k < 500 is trained here.
# Same choice rule as DV1/DV2 v2: best.pt on mAP50 over cam1_val + cam2_val. Testing on all test sets (same and
# other camera) happens on the Mac. No test set is touched here. Finished runs are skipped. Run inside tmux on ws6.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
T=$D/train_sets
POOLS=$D/pool_v2
LOG=$WORK_ROOT/logs/v2_dv3b; mkdir -p "$LOG"
SEEDS=${SEEDS:-"0 1 2 3 4"}
VAL=$LOG/val_list.txt
: > "$VAL"
for p in cam1_val cam2_val; do ls -d "$POOLS/$p"/*/images/*.jpg >> "$VAL" || { echo "missing pool $p"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD) start $(date); val: $(wc -l < "$VAL") images"

ks() { case $1 in cam1) echo "10 50 100 200 500 1000 2000 4000";; cam2) echo "10 50 100 200 500 1000 2000";;
                  cam2b) echo "10 50 100 200 500 1000";; esac; }
complete() { [ -f "$1/info.json" ] && [ "$(ls "$1/images" 2>/dev/null | wc -l)" -eq "$2" ]; }
build() {   # set name, camera, k, synthetic or ""
  local n=$3; [ -n "$4" ] && n=$((4000 + $3))
  complete "$T/$1" $n && return
  [ -d "$T/$1" ] && rm -rf "$T/$1"
  local pool; pool=$(ls -d "$POOLS/${2}_train"/*/meta | head -1); pool=${pool%/meta}
  $PY train/build_train_set_files.py --name "$1" ${4:+--synthetic "$4"} --pool "$pool" --real "$3" \
    >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build $1"; return 1; }
}
train() {   # run name, data, seed
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed "$3" --epochs 50 --val-list "$VAL" \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}

# order: small k first over all cameras, so the curves fill from the left
for k in 10 50 100 200 500 1000 2000 4000; do
  for cam in cam1 cam2 cam2b; do
    ks $cam | tr ' ' '\n' | grep -qx $k || continue
    build v2_p9_4000_${cam}_real$k $cam $k v1_p9_4000 || continue
    if [ $k -lt 500 ]; then build v2_${cam}_real$k $cam $k "" || continue; fi
    for s in $SEEDS; do
      train v2dv3b_p9_4000_${cam}_real${k}_yolo26n_s$s "$T/v2_p9_4000_${cam}_real$k" $s
      [ $k -lt 500 ] && train v2dv3b_${cam}_real${k}_yolo26n_s$s "$T/v2_${cam}_real$k" $s
    done
  done
done
$PY eval/val_pools.py --pools "$POOLS/cam1_val" "$POOLS/cam2_val" "$POOLS/cam2b_val" \
  --runs "$WORK_ROOT"/models/runs/v2dv3b_*_yolo26n_s* --device 0 \
  --out "$LOG/val_pools.csv" > "$LOG/val_pools.log" 2>&1 && echo "$(date '+%m-%d %H:%M') val_pools ok"
echo "done $(date)" > "$LOG/v2_dv3b.done"
