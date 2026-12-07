#!/bin/bash
# Evaluation of the Objectron mixing curve (runs/objectron_mixing.sh + runs/objectron_mixing_curve.sh, trained on
# ws6) on the Objectron test split, on the Mac. k = 10, 20, 50, 100, 200, 500, 1000, 1343 Objectron frames, with
# and without 4000 renders; the renders alone (k = 0) as a reference line. The predictions of k = 50, 200, 1000
# and of the renders alone are reused from runs/objectron_eval.sh; the new models' weights are fetched from ws6.
# Output: curve.csv (eval/curve_map.py), a bootstrap of renders + k against k alone for every k
# (eval/bootstrap_map.py) and the figure. Steps that already have their output are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
PY=baselines/.venv/bin/python
O=$WORK_ROOT/datasets/objectron_shoe
M=$WORK_ROOT/models/runs
OLD=$WORK_ROOT/logs/eval_runs/objectron_test/preds
OUT=$WORK_ROOT/logs/eval_runs/objectron_curve
LOG=$WORK_ROOT/logs/objectron_curve_eval; mkdir -p $LOG
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift
  free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge 2 ] || { echo "$(date '+%m-%d %H:%M') STOPPED: only $free GB free"; exit 1; }
  if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; exit 1; fi; }
echo "commit $(git rev-parse --short HEAD) start $(date)"
KS="10 20 50 100 200 500 1000 1343"
P=()
for s in 0 1 2 3 4; do
  for c in p9_4000 p9_4000_obj50 obj50 p9_4000_obj200 obj200 p9_4000_obj1000 obj1000; do
    f=$OLD/${c}_s$s/predictions.json
    [ -f $f ] || { echo "missing $f"; exit 1; }
    P+=(--pred ${c}_s$s=$f)
  done
  for k in 10 20 100 500 1343; do for c in p9_4000_obj$k obj$k; do
    r=obj_${c}_yolo26n_s$s
    if [ ! -f $M/$r/weights/best.pt ]; then
      mkdir -p $M/$r/weights
      rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ \
        && rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ \
        || { echo "could not fetch $r (not trained yet?)"; exit 1; }
    fi
    P+=(--pred ${c}_s$s=$M/$r/weights/best.pt)
  done; done
done
echo "$(date '+%m-%d %H:%M') weights complete"
[ -f $OUT/report.md ] || step eval $PY eval/evaluate.py --drop-dataset --gt $O/test/gt.json --doc-root $O --out $OUT \
  --dataset-name objectron-curve "${P[@]}"
for d in $OLD/*_s[0-4]; do [ -d $OUT/preds/$(basename $d) ] || cp -r $d $OUT/preds/; done
[ -f $OUT/curve.csv ] || step curve $PY eval/curve_map.py --gt $O/test/gt.json --doc-root $O --preds $OUT/preds \
  --report $OUT/report.md --series "4000 renders + k Objectron=p9_4000_obj{n}" --series "k Objectron alone=obj{n}" \
  --hline "4000 renders alone (k = 0)=p9_4000" --x $KS --out $OUT/curve.csv
C=(); for k in $KS; do C+=(--compare p9_4000_obj$k:obj$k); done
[ -f $OUT/bootstrap.csv ] || step bootstrap $PY eval/bootstrap_map.py --gt $O/test/gt.json --doc-root $O --preds $OUT/preds \
  --report $OUT/report.md "${C[@]}" --out $OUT/bootstrap.csv
step plot $PY eval/curve_map.py --plot $OUT/curve.csv --titles "Objectron test" --xlabel "Objectron frames k (log scale)" \
  --png $OUT/objectron_curve.png
echo "done $(date)" > $LOG/objectron_curve_eval.done; echo "$(date '+%m-%d %H:%M') done"
