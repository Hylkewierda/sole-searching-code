#!/usr/bin/env bash
# Sub-question 1, check of 12 Nov 2026: does shoe scale alone explain why the Open Images baseline (runs/final_rq1_oi.sh)
# drops on camera 2b? Same photos and recipe, but each photo is a zoomed-in crop whose shoe sizes follow the renders
# (baselines/build_oi_zoom_pool.py, built on the Mac and copied to $WORK_ROOT/datasets/oi_footwear_zoom/pool).
# N = 500 and 1000 (the sizes compared with renders), 5 seeds, 10 runs. best.pt chosen on camera-1 validation frames.
# Finished runs are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
D=$WORK_ROOT/datasets
LOG=$WORK_ROOT/logs/final_rq1_oizoom; mkdir -p "$LOG"
[ -f "$D/val_cam1/val_list_linux.txt" ] || { echo "missing val_cam1 list"; exit 1; }
[ -d "$D/oi_footwear_zoom/pool/meta" ] || { echo "missing $D/oi_footwear_zoom/pool: copy it from the Mac first"; exit 1; }
echo "commit $(git rev-parse --short HEAD) start $(date)"

for n in 500 1000; do
  s=$D/train_sets/oi_zoom$n
  if [ ! -f "$s/info.json" ]; then
    $PY train/build_train_set_files.py --name oi_zoom$n --pool "$D/oi_footwear_zoom/pool" --real $n \
      >> "$LOG/build_sets.log" 2>&1 || { echo "FAILED to build oi_zoom$n"; exit 1; }
    $PY - "$s/info.json" <<'EOF'
import json, sys
p = sys.argv[1]; d = json.load(open(p)); d["real_labels"] = "Open Images v7 validation, human boxes, zoomed crops (baselines/build_oi_zoom_pool.py)"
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
  for n in 500 1000; do train final_rq1_oizoom${n}_yolo26n_s$s "$D/train_sets/oi_zoom$n" $s; done
done
echo "done $(date)" > "$LOG/final_rq1_oizoom.done"
