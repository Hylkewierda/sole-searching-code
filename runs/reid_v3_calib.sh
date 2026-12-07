#!/usr/bin/env bash
# E5a calibration on the workstation:
#   bash runs/reid_v3_calib.sh
# 1. Regression: v1 test site 0 rendered again with the current generator (camera roles off) must give the same
#    labels as the existing reid_v1_test/site_00000 (images are compared too, Cycles may differ in the last bit).
# 2. The 8 grid points of configs/reid_v3_calib/ on train sites 200-203 (not the training sites 0-59; smoke only,
#    never used for training).
# 3. reid/render_stats.py against the real medians of 3-5 Nov (reid_targets/real_targets.json, numbers only).
# Finished sites are skipped (site.json), so it can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
R=$WORK_ROOT/renders
LOG=$WORK_ROOT/logs/reid_v3_calib; mkdir -p "$LOG"
echo "commit $(git rev-parse --short HEAD) start $(date)"

bproc generator/scene_pairs.py configs/reid_v1.yaml reid_v1_regress_test --split test --first-site 0 --num-sites 1 \
  > "$LOG/regress.log" 2>&1 || { echo "regression render FAILED"; exit 1; }
a=$R/reid_v1_test/site_00000; b=$R/reid_v1_regress_test/site_00000
if diff -rq "$a/labels" "$b/labels" > /dev/null && diff -rq "$a/labels_pair" "$b/labels_pair" > /dev/null; then
  echo "regression: labels identical"
else
  echo "regression: LABELS DIFFER, stop"; exit 1
fi
differ=$(cd "$a/images" && md5sum *.jpg | (cd "$b/images" && md5sum -c --quiet 2>/dev/null | wc -l))
echo "regression: $(ls "$a/images" | wc -l) images, $differ differ in bytes"

for cfg in configs/reid_v3_calib/*.yaml; do
  name=reid_v3_calib_$(basename "$cfg" .yaml)
  echo "$(date '+%m-%d %H:%M') render $name"
  bproc generator/scene_pairs.py "$cfg" "$name" --split train --first-site 200 --num-sites 4 \
    > "$LOG/$name.log" 2>&1 || { echo "FAILED $name"; exit 1; }
done
$PY -m reid.render_stats --target reid_targets/real_targets.json "$R"/reid_v3_calib_* | tee "$LOG/calibration.md"
echo "done $(date)" > "$LOG/reid_v3_calib.done"
