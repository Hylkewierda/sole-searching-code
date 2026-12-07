#!/usr/bin/env bash
# Leave-one-out ablation on pilot 9 (sub-question 2) again on the workstation, with 5 seeds instead of 3,
# so that it matches the final runs: same device (CUDA), same model choice (best.pt on mAP50 on the camera-1
# validation set of 10-11 Oct) and the same 50 epochs. Training data are the 500-image ablation renders of
# 11 Oct (renders/ablation/<condition>, copied from the Mac on 25 Oct 2026, checksums equal); the reference is
# final_p9_500_yolo26n_s0-4 from runs/final_synth.sh (the same 500 pilot-9 scenes), so it is not trained again.
# Evaluation on the test sets happens on the Mac (test sets stay local).
# Data, runs and logs live under WORK_ROOT (on the workstation a local copy, see .env); runs/sync_to_share.sh copies them.
# Finished runs (50 epochs in results.csv) are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
LOG=$WORK_ROOT/logs/final_ablation; mkdir -p "$LOG"
VAL=$WORK_ROOT/datasets/val_cam1/val_list_linux.txt
[ -f "$VAL" ] || { echo "missing $VAL (made by runs/final_synth.sh)"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
for s in 0 1 2 3 4; do for c in no_look no_layout no_swing no_blur no_bikes; do
  name=final_abl_${c}_yolo26n_s$s
  f=$WORK_ROOT/models/runs/$name/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
  echo "$(date '+%m-%d %H:%M') start $name"
  $PY train/train_yolo.py --data "ablation/$c" --name "$name" --seed $s --epochs 50 --val-list "$VAL" \
    --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
done; done
echo "done $(date)" > "$LOG/final_ablation.done"
