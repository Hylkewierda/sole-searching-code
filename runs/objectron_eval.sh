#!/bin/bash
# Evaluation of the Objectron mixing runs (runs/objectron_mixing.sh, trained on ws6) on the Objectron test split
# (official test videos, one frame per video), plus the two-level bootstrap of the same comparisons as on the
# cameras. Only weights/best.pt is needed here (copied to WORK_ROOT/models/runs). Restartable.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
PY=baselines/.venv/bin/python
O=$WORK_ROOT/datasets/objectron_shoe
OUT=$WORK_ROOT/logs/eval_runs/objectron_test
LOG=$WORK_ROOT/logs/objectron_eval; mkdir -p $LOG
echo "commit $(git rev-parse --short HEAD) start $(date)"
P=()
for s in 0 1 2 3 4; do for n in p9_4000 p9_4000_obj50 obj50 p9_4000_obj200 obj200 p9_4000_obj1000 obj1000; do
  w=$WORK_ROOT/models/runs/obj_${n}_yolo26n_s$s/weights/best.pt
  [ -f "$w" ] || { echo "missing $w"; exit 1; }
  P+=(--pred ${n}_s$s=$w)
done; done
free=$(df -g "$HOME" | awk 'NR==2{print $4}'); [ "$free" -ge 2 ] || { echo "STOPPED: only $free GB free"; exit 1; }   # datasets are dropped after the report
[ -f $OUT/report.md ] || $PY eval/evaluate.py --drop-dataset --gt $O/test/gt.json --doc-root $O --out $OUT \
  --dataset-name objectron-test "${P[@]}" > $LOG/eval.log 2>&1 || { echo "FAILED eval"; exit 1; }
C=(); for k in 50 200 1000; do C+=(--compare p9_4000_obj$k:obj$k); done
C+=(--compare p9_4000:obj50 --compare p9_4000:obj200)
$PY eval/bootstrap_map.py --gt $O/test/gt.json --doc-root $O --preds $OUT/preds --report $OUT/report.md "${C[@]}" \
  --out $OUT/bootstrap.csv > $LOG/bootstrap.log 2>&1 || { echo "FAILED bootstrap"; exit 1; }
echo "done $(date)" > $LOG/objectron_eval.done
