#!/usr/bin/env bash
# Final runs on the workstation, synthetic only: the frozen generator (tag generator-final, pilot 9)
# with 4000 renders (v1_p9_4000) and with its first 500 (v1_pilot500_v9, identical scenes), 5 seeds each.
# All final runs train on ws6, never partly on the Mac (seeds on CUDA and MPS differed, 20 Oct 2026).
# best.pt is chosen on mAP50 on the camera-1 validation set of 10-11 Oct (runs/make_valsets.sh), days that
# no test set or training pool uses. Evaluation on the test sets happens on the Mac (test sets stay local).
# Data, runs and logs live under WORK_ROOT: on the workstation a local copy (~/lowview-work, see .env), because the
# share drops whenever the lab VPN expires (every ~12 h); runs/sync_to_share.sh copies them to the share.
# Finished runs (50 epochs in results.csv) are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
LOG=$WORK_ROOT/logs/final_synth; mkdir -p "$LOG"
VAL=$WORK_ROOT/datasets/val_cam1/val_list_linux.txt
[ -f "$VAL" ] || sed "s|^${REAL_LIST_PREFIX:-/path/to/labeling/data/}|$WORK_ROOT/datasets/|" \
  "$WORK_ROOT/datasets/val_cam1/val_list.txt" > "$VAL"
echo "commit $(git rev-parse --short HEAD) start $(date)"
for s in 0 1 2 3 4; do for data in v1_p9_4000 v1_pilot500_v9; do
  n=${data#v1_}; n=${n/pilot500_v9/p9_500}
  name=final_${n}_yolo26n_s$s
  f=$WORK_ROOT/models/runs/$name/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
  echo "$(date '+%m-%d %H:%M') start $name"
  $PY train/train_yolo.py --data "$data" --name "$name" --seed $s --epochs 50 --val-list "$VAL" \
    --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
done; done
echo "done $(date)" > "$LOG/final_synth.done"
