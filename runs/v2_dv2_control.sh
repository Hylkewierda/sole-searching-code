#!/usr/bin/env bash
# Control for the crowd variant of DV2 v2 (19 Nov 2026): crowd (4000 renders, 0-10 people) has 21,907 shoe boxes,
# pilot 9 at 4000 renders only 7,573. To tell "more crowded scenes" from "more labelled shoes", pilot 9 is trained on
# the first 11,514 renders of v1_p9_20000 (nested with v1_p9_4000), which hold exactly 21,907 boxes. Same training as
# v2_dv2_train.sh (5 seeds, 50 epochs, best.pt on cam1_val + cam2_val). Note that 11,514 images also mean ~2.9x more
# gradient steps than the 4000-image runs. Runs next to DV3b. Run inside tmux on ws6.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
LOG=$WORK_ROOT/logs/v2_dv2; mkdir -p "$LOG"
VAL=$LOG/val_list.txt   # written by v2_dv2_train.sh
N=11514
SRC=$WORK_ROOT/renders/v1_p9_20000
DST=$WORK_ROOT/renders/v1_p9_boxmatch_$N
SEEDS=${SEEDS:-"0 1 2 3 4"}
echo "commit $(git rev-parse --short HEAD) control start $(date)"
[ -s "$VAL" ] || { echo "missing $VAL"; exit 1; }

if [ ! -d "$DST/meta" ]; then   # train_yolo.py reads images/, labels/ and meta/ (scene metadata per image)
  mkdir -p "$DST/images" "$DST/labels" "$DST/meta"
  for i in $(seq 0 $((N - 1))); do
    f=$(printf "%06d" $i)
    ln -sf "$SRC/images/$f.jpg" "$DST/images/$f.jpg"
    ln -sf "$SRC/labels/$f.txt" "$DST/labels/$f.txt"
    ln -sf "$SRC/meta/$f.json" "$DST/meta/$f.json"
  done
fi
echo "$(ls "$DST/images" | wc -l) images, $(cat "$DST"/labels/*.txt | wc -l) boxes"

for s in $SEEDS; do
  name=v2ctl_p9box${N}_yolo26n_s$s f=$WORK_ROOT/models/runs/v2ctl_p9box${N}_yolo26n_s$s/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && { echo "$(date '+%m-%d %H:%M') skip $name"; continue; }
  echo "$(date '+%m-%d %H:%M') start $name"
  $PY train/train_yolo.py --data "v1_p9_boxmatch_$N" --name "$name" --seed "$s" --epochs 50 --val-list "$VAL" \
    --cache ram --device 0 > "$LOG/$name.log" 2>&1 \
    && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
done
echo "done $(date)" > "$LOG/v2_dv2_control.done"
