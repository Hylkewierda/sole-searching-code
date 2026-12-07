#!/usr/bin/env bash
# Sub-question 1, the missing baseline of the proposal (12 Nov 2026): YOLO26n trained on Open Images footwear, the
# largest existing (eye-level) shoe dataset, at the same sizes and with the same recipe as renders, Flying Shoes and
# real frames in runs/final_rq1.sh (N = 500 and 1000), plus N = 2000 (the validation split has only ~2070 usable images). 15 runs.
# Pool: baselines/build_oi_pool.py on the Mac (ws6 has no internet), copied to $WORK_ROOT/datasets/oi_footwear/pool.
# Sets are nested (500 in 1000 in 2000). Labels are the human Open Images boxes, not OWLv2.
# best.pt as renders and Flying Shoes: chosen on the camera-1 validation frames.
# Finished runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
LOG=$WORK_ROOT/logs/final_rq1_oi; mkdir -p "$LOG"
[ -f "$D/val_cam1/val_list_linux.txt" ] || { echo "missing val_cam1 list"; exit 1; }
[ -d "$D/oi_footwear/pool/meta" ] || { echo "missing $D/oi_footwear/pool: copy it from the Mac first"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"

for n in 500 1000 2000; do
  s=$D/train_sets/oi_footwear$n
  if [ ! -f "$s/info.json" ]; then
    $PY train/build_train_set_files.py --name oi_footwear$n --pool "$D/oi_footwear/pool" --real $n \
      >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build oi_footwear$n"; exit 1; }
    $PY - "$s/info.json" <<'EOF'
import json, sys
p = sys.argv[1]; d = json.load(open(p)); d["real_labels"] = "Open Images v7 validation, human boxes"
json.dump(d, open(p, "w"), indent=1)
EOF
  fi
done

train() {   # name, data, seed
  local f=$WORK_ROOT/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $1"; return; }
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed $3 --epochs 50 --val-list "$D/val_cam1/val_list_linux.txt" \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}
for s in 0 1 2 3 4; do
  for n in 500 1000 2000; do train final_rq1_oi_footwear${n}_yolo26n_s$s "$D/train_sets/oi_footwear$n" $s; done
done
echo "done $(date)" > "$LOG/final_rq1_oi.done"
