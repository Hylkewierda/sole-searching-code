#!/usr/bin/env bash
# Second object class for the thesis (3 Dec 2026): lower-body boxes from hand-labeled real frames of several low
# cameras, with renders of the crowd variant without and with the privacy visor (same 4000 images, scenes 0-1999).
#   real alone      k = 100 300 1000 3000 all (nested, fixed mixed order over the training locations)
#   real + 4000 crowd renders, real + 4000 visor renders   same k
#   renders alone   4000 crowd, 4000 visor
# Same recipe as DV3b v2 (YOLO26n, 50 epochs, best.pt on mAP50 over real validation frames) except
# --val-fraction 0, so k is the number of real frames actually trained on. best.pt is chosen on val_select
# (half of the validation days of the training locations); test_known (the other half) and test_new (two
# locations never trained on) are only evaluated at the end. Seeds 0-2, one seed at a time. Finished runs are
# skipped. Waits for the visor render and for the GPU. Run inside tmux on ws6.
# Usage: REAL=... SPLIT=... MANIFEST=... runs/v2_person_curve.sh
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets; T=$D/train_sets
LOG=$WORK_ROOT/logs/v2_person; mkdir -p "$LOG"
SEEDS=${SEEDS:-"0 1 2"}
echo "commit $(git rev-parse --short HEAD) start $(date)"
until [ -f "$WORK_ROOT/logs/visor/lane0.done" ] && [ -f "$WORK_ROOT/logs/visor/lane1.done" ]; do sleep 60; done
while pgrep -f "train_ft.py|eval_v2.py|miss_analysis.py" > /dev/null; do sleep 60; done
echo "$(date '+%m-%d %H:%M') render done, GPU free"
if [ ! -f "$T/person_visor_only/info.json" ]; then
  $PY train/build_person_sets.py --real "$REAL" --split "$SPLIT" --manifest "$MANIFEST" \
    --crowd "$WORK_ROOT/renders/person_dog_v1/crowd" --visor "$WORK_ROOT/renders/visor_v1/crowd_visor" \
    > "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build sets"; exit 1; }
fi
cat "$LOG/build_sets.log"
VAL=$D/person_real/val_select.txt
KMAX=$(wc -l < "$D/person_real/pool.txt")
train() {   # run name, set dir, seed
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed "$3" --epochs 50 --val-list "$VAL" --val-fraction 0 \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}
for s in $SEEDS; do
  for c in crowd visor; do train v2person_${c}_only_yolo26n_s$s "$T/person_${c}_only" $s; done
  for k in 100 300 1000 3000 $KMAX; do
    for c in real crowd visor; do train v2person_${c}_k${k}_yolo26n_s$s "$T/person_${c}_k$k" $s; done
  done
  $PY eval/person_eval.py --real "$D/person_real" --runs "$WORK_ROOT"/models/runs/v2person_*_s$s \
    --out "$LOG/results.csv" > "$LOG/eval_s$s.log" 2>&1 && echo "$(date '+%m-%d %H:%M') eval seed $s ok"
done
echo "all done $(date)"
