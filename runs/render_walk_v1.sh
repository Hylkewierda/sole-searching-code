#!/usr/bin/env bash
# Walking sequences v1 (research question 4, following shoes over time) on the workstation, 29 Oct 2026.
# 100 sequences of 2-3 s at 30 fps (~7500 frames), rendered in blocks of 10 so a crash costs little; finished
# sequences are skipped (meta/sequence.json marks a sequence done), so the script can be restarted.
# Then audit GIFs of the first 10 sequences (scripts/audit_walk.py). Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
OUT=walk_v1
LOG=$WORK_ROOT/logs/walk_v1; mkdir -p "$LOG"
echo "commit $(git rev-parse --short HEAD) start $(date)"
for first in $(seq 0 10 90); do
  echo "$(date '+%m-%d %H:%M') render block $first"
  bproc generator/scene_walk.py configs/walk_v1.yaml "$OUT" --first-seq "$first" --num-seqs 10 \
    > "$LOG/render_$(printf %03d "$first").log" 2>&1 || { echo "$(date '+%m-%d %H:%M') block $first FAILED"; exit 1; }
  grep -h "^seq " "$LOG/render_$(printf %03d "$first").log" | tail -1
  [ "$first" = 0 ] && baselines/.venv/bin/python scripts/audit_walk.py "$WORK_ROOT/renders/$OUT" --out "$LOG/audit" --seqs 0-9 > "$LOG/audit.log" 2>&1
done
echo "$(date '+%m-%d %H:%M') done: $(ls -d "$WORK_ROOT/renders/$OUT"/seq_*/meta/sequence.json | wc -l) sequences"
echo "done $(date)" > "$LOG/walk_v1.done"
