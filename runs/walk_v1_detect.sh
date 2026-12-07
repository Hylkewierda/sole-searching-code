#!/bin/bash
# Detections on the 100 walking sequences (walk_v1) for the tracking evaluation (eval/eval_walk_tracking.py).
# Detector fixed per comparison: the 5 seeds of the synthetic-only final model (p9_4000, same world as the
# sequences) and, as a check closer to deployment, the 5 seeds of p9_4000 + 1000 real camera-2 frames.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
LOG=$WORK_ROOT/logs/walk_v1; mkdir -p $LOG
M=$WORK_ROOT/models/runs
P=()
for s in 0 1 2 3 4; do
  P+=(--model p9_4000_s$s=$M/final_p9_4000_yolo26n_s$s/weights/best.pt)
  P+=(--model mix_p9_4000_cam2_real1000_s$s=$M/final_mix_p9_4000_cam2_real1000_yolo26n_s$s/weights/best.pt)
done
echo "commit $(git rev-parse --short HEAD) start $(date)"
baselines/.venv/bin/python scripts/detect_walk.py $WORK_ROOT/renders/walk_v1 --out $WORK_ROOT/detections/walk_v1 \
  "${P[@]}" > $LOG/detect.log 2>&1 && touch $LOG/detect.done
echo "end $(date) exit $?"
