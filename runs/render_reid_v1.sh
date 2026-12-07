#!/usr/bin/env bash
# Re-identification passages v1 (research question 4) on the workstation, 2 Nov 2026: generator/scene_pairs.py
# with configs/reid_v1.yaml. Train split: sites 0-59, test split: sites 0-19 (shoe models disjoint), about 8
# identities x 2 cameras x 2 passages x 5 frames per site, ~2500 passages in all, ~5 min per site.
# Waits until the runs of sub-question 1 (runs/final_rq1.sh) are done, so the GPU is free. Renders in blocks of
# 5 sites (one headless Blender grows over many scenes); finished sites are skipped (site.json marks a site done),
# so the script can be restarted. Then contact sheets of the first two sites per split. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
LOG=$WORK_ROOT/logs/reid_v1; mkdir -p "$LOG"
while [ ! -f "$WORK_ROOT/logs/final_rq1/final_rq1.done" ]; do sleep 300; done
echo "commit $(git rev-parse --short HEAD) start $(date)"
for split in train:60 test:20; do
  name=${split%%:*}; n=${split##*:}
  for first in $(seq 0 5 $(( n - 1 ))); do
    echo "$(date '+%m-%d %H:%M') render $name sites $first-$(( first + 4 ))"
    bproc generator/scene_pairs.py configs/reid_v1.yaml "reid_v1_$name" --split "$name" --first-site "$first" \
      --num-sites 5 > "$LOG/render_${name}_$(printf %03d "$first").log" 2>&1 \
      || { echo "$(date '+%m-%d %H:%M') block $name $first FAILED"; exit 1; }
    grep -h "^site " "$LOG/render_${name}_$(printf %03d "$first").log" | tail -1
    [ "$first" = 0 ] && baselines/.venv/bin/python scripts/audit_pairs.py "$WORK_ROOT/renders/reid_v1_$name" \
      --out "$LOG/audit_$name" --sites 0-1 > "$LOG/audit_$name.log" 2>&1
  done
done
echo "$(date '+%m-%d %H:%M') done: $(ls "$WORK_ROOT"/renders/reid_v1_*/site_*/site.json | wc -l) sites"
echo "done $(date)" > "$LOG/reid_v1.done"
