#!/usr/bin/env bash
# E5a on the workstation, after the calibration:
#   bash runs/reid_v3_roles.sh
# Renders configs/reid_v3_roles.yaml (reid_v1 + the calibrated camera roles, committed before this run): test sites
# 0-19, then train sites 0-59, same seed as v1. Then M3 D, 5 seeds, reid/train.py defaults on the 60 train sites
# (as reid_v1/m3_D_s*), and the synthetic check on the v1 and the v3 test sites. Finished steps are skipped, so it
# can be restarted. Scoring on the real store days happens on the Mac (runs/reid_store.sh). Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
export HF_HUB_OFFLINE=1
PY=baselines/.venv/bin/python
R=$WORK_ROOT/renders
M=$WORK_ROOT/models/reid_v3roles
OUT=$WORK_ROOT/eval/reid_v3roles
LOG=$WORK_ROOT/logs/reid_v3_roles; mkdir -p "$LOG" "$M" "$OUT"
[ -f configs/reid_v3_roles.yaml ] || { echo "configs/reid_v3_roles.yaml missing (calibrate first)"; exit 1; }
git diff --quiet HEAD -- configs/reid_v3_roles.yaml || { echo "configs/reid_v3_roles.yaml not committed"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
for set in test:20 train:60; do
  split=${set%%:*}; n=${set##*:}; out=reid_v3_roles_$split
  for first in $(seq 0 5 $(( n - 1 ))); do
    echo "$(date '+%m-%d %H:%M') render $out sites $first-$(( first + 4 ))"
    bproc generator/scene_pairs.py configs/reid_v3_roles.yaml "$out" --split "$split" --first-site "$first" \
      --num-sites 5 > "$LOG/render_${out}_$(printf %03d "$first").log" 2>&1 \
      || { echo "$(date '+%m-%d %H:%M') block $out $first FAILED"; exit 1; }
  done
done
for s in 0 1 2 3 4; do
  n=m3_D_s$s
  if [ ! -f "$M/$n/model.pt" ]; then
    echo "$(date '+%m-%d %H:%M') train $n"
    $PY -m reid.train "$R/reid_v3_roles_train" --crop D --seed $s --out "$M/$n" > "$LOG/train_$n.log" 2>&1 \
      || { echo "FAILED train $n"; exit 1; }
  fi
  for t in reid_v1_test reid_v3_roles_test; do
    [ -f "$OUT/$t/results_$n.json" ] || $PY -m reid.evaluate "$R/$t" --method m1 --weights "$M/$n/model.pt" \
      --crops D --name $n --out "$OUT/$t" > "$LOG/eval_${t}_$n.log" 2>&1 || echo "FAILED eval $t $n"
  done
done
# the v1 models on the roles test sites too, so both models are seen on both kinds of renders
for s in 0 1 2 3 4; do
  n=m3_D_s$s; t=reid_v3_roles_test
  [ -f "$OUT/v1_models/results_$n.json" ] || $PY -m reid.evaluate "$R/$t" --method m1 \
    --weights "$WORK_ROOT/models/reid_v1/$n/model.pt" --crops D --name $n --out "$OUT/v1_models" \
    > "$LOG/eval_v1model_$n.log" 2>&1 || echo "FAILED eval v1 model $n"
done
$PY -m reid.collect "$OUT/v1_models" > "$OUT/v1_models/summary.md" 2>> "$LOG/collect.log"
for t in reid_v1_test reid_v3_roles_test; do $PY -m reid.collect "$OUT/$t" > "$OUT/$t/summary.md" 2>> "$LOG/collect.log"; done
echo "done $(date)" > "$LOG/reid_v3_roles.done"
