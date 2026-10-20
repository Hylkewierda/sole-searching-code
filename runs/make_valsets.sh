#!/bin/bash
# Validation sets for choosing best.pt, one per camera, on days that no training pool or test set uses:
# camera 1 10-11 Oct (pool 1 is up to 5 Oct, pool 2 6-9 Oct, test set 29 Aug-5 Oct),
# camera 2 18 Oct (test set 13-15 Oct, pool 16-17 Oct). One frame per passage, 500 frames each,
# downloaded by labeling/build_real_pool.py, then OWLv2 pseudo-labels. Writes
# labeling/data/val_cam{1,2}/val_list.txt for train/train_yolo.py --val-list.
# The OWLv2 threshold is still 0.205 (chosen on the camera-1 test set); rerun the pseudo_label step
# with --conf once a threshold is chosen on hand-corrected validation frames.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
CONF=${CONF:-0.205}
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift; if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
for c in "1 Woonkamer woonkamer 2026-10-10 2026-10-12" "2 Haven-test haven-test 2026-10-18 2026-10-19"; do
  set -- $c; D=$L/data/val_cam$1
  [ -f $D/manifest_pool.json ] || step "download cam$1" sh -c "cd $L && .venv/bin/python build_real_pool.py --n 500 --device $2 --since $4 --until $5 --pool-dir data/val_cam$1"
  [ -f $D/owlv2/predictions.json ] || step "owlv2 cam$1" $PY baselines/predict_owlv2.py --images $D/$3/images --out $D/owlv2
  step "pseudo_label cam$1" sh -c "cd $L && .venv/bin/python build_real_pool.py --pool-dir data/val_cam$1 --pseudo-label data/val_cam$1/owlv2/predictions.json --conf $CONF"
  ls -d $D/$3/images/*.jpg > $D/val_list.txt
  echo "cam$1: $(wc -l < $D/val_list.txt) validation images"
done
