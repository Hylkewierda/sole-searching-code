#!/usr/bin/env bash
# Re-identification passages v2 (research question 4) on the workstation, 3 Nov 2026: generator/scene_pairs.py
# with configs/reid_v2.yaml (counted trousers and socks, shoe colour variants, leg control in the test sites) and
# configs/reid_v2_clothes.yaml (v1 + the clothes only). Same seed as v1, so site k of a split has v1's cameras and
# passages. Order: v2 test sites 0-39 first (40 instead of v1's 20, for enough leg-control queries; 0-19 pair with
# v1), then clothes-only test sites 0-19 (paired with v1 test, only the clothes differ), then v2 train sites 0-59.
# About 4 min per site, ~8 h in all. Blocks of 5 sites, finished sites skipped (site.json), so it can be restarted;
# contact sheets of the first two sites per set. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
LOG=$WORK_ROOT/logs/reid_v2; mkdir -p "$LOG"
echo "commit $(git rev-parse --short HEAD) start $(date)"
for set in reid_v2:test:40 reid_v2_clothes:test:20 reid_v2:train:60; do
  IFS=: read cfg split n <<< "$set"
  out=${cfg}_$split
  for first in $(seq 0 5 $(( n - 1 ))); do
    echo "$(date '+%m-%d %H:%M') render $out sites $first-$(( first + 4 ))"
    bproc generator/scene_pairs.py "configs/$cfg.yaml" "$out" --split "$split" --first-site "$first" \
      --num-sites 5 > "$LOG/render_${out}_$(printf %03d "$first").log" 2>&1 \
      || { echo "$(date '+%m-%d %H:%M') block $out $first FAILED"; exit 1; }
    grep -h "^site " "$LOG/render_${out}_$(printf %03d "$first").log" | tail -1
    [ "$first" = 0 ] && baselines/.venv/bin/python scripts/audit_pairs.py "$WORK_ROOT/renders/$out" \
      --out "$LOG/audit_$out" --sites 0-1 > "$LOG/audit_$out.log" 2>&1
  done
done
echo "$(date '+%m-%d %H:%M') done: $(ls "$WORK_ROOT"/renders/reid_v2_*/site_*/site.json | wc -l) sites"
echo "done $(date)" > "$LOG/reid_v2.done"
