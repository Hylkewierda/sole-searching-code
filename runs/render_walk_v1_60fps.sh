#!/usr/bin/env bash
# The first 30 walking sequences of walk_v1 again at 60 fps (configs/walk_v1_60fps.yaml), 29 Oct 2026, then the
# detections of the same 10 models as runs/walk_v1_detect.sh. Blocks of 10; finished sequences and detection
# files are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
OUT=walk_v1_60fps
LOG=$WORK_ROOT/logs/$OUT; mkdir -p "$LOG"
echo "commit $(git rev-parse --short HEAD) start $(date)"
for first in 0 10 20; do
  echo "$(date '+%m-%d %H:%M') render block $first"
  bproc generator/scene_walk.py configs/walk_v1_60fps.yaml "$OUT" --first-seq "$first" --num-seqs 10 \
    > "$LOG/render_$(printf %03d "$first").log" 2>&1 || { echo "$(date '+%m-%d %H:%M') block $first FAILED"; exit 1; }
  grep -h "^seq " "$LOG/render_$(printf %03d "$first").log" | tail -1
  [ "$first" = 0 ] && baselines/.venv/bin/python scripts/audit_walk.py "$WORK_ROOT/renders/$OUT" --out "$LOG/audit" --seqs 0-3 > "$LOG/audit.log" 2>&1
done
M=$WORK_ROOT/models/runs
P=()
for s in 0 1 2 3 4; do
  P+=(--model p9_4000_s$s=$M/final_p9_4000_yolo26n_s$s/weights/best.pt)
  P+=(--model mix_p9_4000_cam2_real1000_s$s=$M/final_mix_p9_4000_cam2_real1000_yolo26n_s$s/weights/best.pt)
done
echo "$(date '+%m-%d %H:%M') detect"
baselines/.venv/bin/python scripts/detect_walk.py "$WORK_ROOT/renders/$OUT" --out "$WORK_ROOT/detections/$OUT" \
  "${P[@]}" > "$LOG/detect.log" 2>&1 || { echo "$(date '+%m-%d %H:%M') detect FAILED"; exit 1; }
echo "done $(date)" > "$LOG/$OUT.done"
echo "$(date '+%m-%d %H:%M') done"
