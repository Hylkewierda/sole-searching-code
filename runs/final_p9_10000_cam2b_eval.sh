#!/bin/bash
# The 10000-render models (runs/final_p9_10000.sh) on camera-2 test set 2b (new angle, runs/final_cam2b_eval.sh),
# where the renders matter most; the 4000-render counterparts reuse their saved predictions on 2b.
# Bootstrap: 10000 vs 4000 renders, alone and + 50 real frames of each camera, all and countable shoes.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd)
LOG=$WORK_ROOT/logs/final_p9_10000_cam2b_eval; mkdir -p $LOG
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
GT=$L/data/eval/labels/export_cam2b.json
OLD=data/eval/results_final_cam2b_full/preds
echo "commit $(git rev-parse --short HEAD) start $(date)"
P=()
for s in 0 1 2 3 4; do
  for c in p9_10000 mix_p9_10000_cam1_real50 mix_p9_10000_cam2_real50; do
    w=$M/final_${c}_yolo26n_s$s/weights/best.pt
    [ -f "$w" ] || { echo "missing $w"; exit 1; }
    P+=(--pred ${c}_s$s=$w)
  done
  for c in p9_4000 mix_p9_4000_cam1_real50 mix_p9_4000_cam2_real50; do P+=(--pred ${c}_s$s=$L/$OLD/${c}_s$s/predictions.json); done
done
out=data/eval/results_final_p10000_cam2b_full
[ -f $L/$out/report.md ] || (cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --out $out --dataset-name lowview-p10000-cam2b-full ${P[*]} > $LOG/eval_full.log 2>&1) || { echo FAILED eval_full; exit 1; }
# evaluate.py writes preds/ only for detectors it ran; copy the reused 4000-render predictions next to them
for s in 0 1 2 3 4; do for c in p9_4000 mix_p9_4000_cam1_real50 mix_p9_4000_cam2_real50; do
  [ -d $L/$out/preds/${c}_s$s ] || cp -r $L/$OLD/${c}_s$s $L/$out/preds/; done; done
Q=(); for spec in "${P[@]}"; do [ "$spec" = --pred ] && continue; n=${spec%%=*}; Q+=(--pred $n=$L/$out/preds/$n/predictions.json); done
out2=data/eval/results_final_p10000_cam2b_countable
[ -f $L/$out2/report.md ] || (cd $L && $REPO/$PY $REPO/eval/evaluate.py --drop-dataset --gt $GT --doc-root data --ignore-label foot --countable --out $out2 --dataset-name lowview-p10000-cam2b-countable ${Q[*]} > $LOG/eval_countable.log 2>&1) || { echo FAILED eval_countable; exit 1; }
C=(--compare p9_10000:p9_4000 --compare mix_p9_10000_cam1_real50:mix_p9_4000_cam1_real50 --compare mix_p9_10000_cam2_real50:mix_p9_4000_cam2_real50)
for sub in full countable; do
  F=""; [ $sub = countable ] && F=--countable
  o=data/eval/results_final_p10000_cam2b_$sub
  [ -f $L/$o/bootstrap.csv ] || (cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $out/preds --report $o/report.md ${C[*]} --out $o/bootstrap.csv > $LOG/boot_$sub.log 2>&1) || { echo FAILED boot_$sub; exit 1; }
done
echo "done $(date)" > $LOG/final_p9_10000_cam2b_eval.done; echo "$(date '+%m-%d %H:%M') done"
