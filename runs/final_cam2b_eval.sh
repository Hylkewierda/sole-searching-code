#!/bin/bash
# Evaluation of the 70 final models (runs/final_eval.sh) on test set 2b of camera 2 (Label Studio project 7,
# 300 frames of the new garden-centre angle, 413 shoes). The frames are the backlog the Pi uploaded after the
# backend outage (captured 25-26 Oct and the morning of 27 Oct 2026, filed under 27 Oct); they were sampled by
# upload window (sample_eval_frames.py --uploaded). Same models, same comparisons as test set "cam2later".
# The countable variant needs visibility/recognisability on every shoe, so it is skipped until they are filled.
# FiftyOne datasets are dropped after each step (--drop-dataset): the Mac disk is nearly full.
# Steps that already have a report are skipped, so the script can be restarted.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_cam2b_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
GT=$L/data/eval/labels/export_cam2b.json
# predicting 70 models on new frames grows the FiftyOne database by ~1-1.5 GB before it is dropped; the countable
# step and the bootstrap reuse the saved predictions and need less (27 Oct 2026: stopped at 1 GB free after the full step)
MIN_FREE_GB=3; [ -f $L/data/eval/results_final_cam2b_full/report.md ] && MIN_FREE_GB=2
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge $MIN_FREE_GB ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free (need $MIN_FREE_GB)"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
NAMES=()
for s in 0 1 2 3 4; do
  NAMES+=(p9_4000_s$s p9_500_s$s)
  for cam in 1 2; do for k in 50 200 1000; do
    [ $cam = 1 ] && r=oct_real$k || r=cam2_real$k
    NAMES+=(mix_p9_4000_cam${cam}_real${k}_s$s mix_${r}_s$s)
  done; done
done
P=()
for n in "${NAMES[@]}"; do
  w=$M/final_${n%_s*}_yolo26n_s${n##*_s}/weights/best.pt
  [ -f "$w" ] || { echo "missing $w"; exit 1; }
  P+=(--pred $n=$w)
done
out=data/eval/results_final_cam2b_full
[ -f $L/$out/report.md ] || step eval_full sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-final-cam2b-full ${P[*]} > $LOG/eval_full.log 2>&1"
missing=$(python3 -c "
import json; n=0
for t in json.load(open('$GT')):
    res=[a for a in t['annotations'] if not a.get('was_cancelled')][-1]['result']
    att={r['id'] for r in res if r['type']!='rectanglelabels'}
    n+=sum(1 for r in res if r['type']=='rectanglelabels' and r['value']['rectanglelabels'][0]=='shoe' and r['id'] not in att)
print(n)")
SUBS=full
if [ "$missing" = 0 ]; then
  SUBS="full countable"
  Q=(); for n in "${NAMES[@]}"; do Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
  out2=data/eval/results_final_cam2b_countable
  [ -f $L/$out2/report.md ] || step eval_countable sh -c "cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-final-cam2b-countable ${Q[*]} > $LOG/eval_countable.log 2>&1"
else
  echo "$(date '+%m-%d %H:%M') countable skipped: $missing shoes without visibility/recognisability"
fi
C=()
for k in 50 200 1000; do C+=(--compare mix_p9_4000_cam1_real$k:mix_oct_real$k --compare mix_p9_4000_cam2_real$k:mix_cam2_real$k); done
for b in p9_500 mix_oct_real50 mix_oct_real200 mix_cam2_real50 mix_cam2_real200; do C+=(--compare p9_4000:$b); done
MIN_FREE_GB=0   # the bootstrap only reads the saved predictions and writes a small CSV
for sub in $SUBS; do
  F=""; [ $sub = countable ] && F=--countable
  o=data/eval/results_final_cam2b_$sub
  [ -f $L/$o/bootstrap.csv ] || step boot_$sub sh -c "cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_$sub.log 2>&1"
done
[ "$missing" = 0 ] && echo "done $(date)" > $LOG/final_cam2b_eval.done
echo "$(date '+%m-%d %H:%M') end"
