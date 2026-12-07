#!/bin/bash
# Testing of DV3b v2 (runs/v2_dv3b.sh on ws6) on the Mac: 4000 pilot-9 renders + k real frames of one camera
# against k real frames alone, per training camera (cam1, cam2, cam2b), on all labelled test sets.
# Conditions in the preds folder per test set:
#   mix_<cam>_<k>   = v2dv3b_p9_4000_<cam>_real<k>     (trained by v2_dv3b.sh)
#   real_<cam>_<k>  = v2dv3b_<cam>_real<k> for k < 500 (v2_dv3b.sh), for k >= 500 the DV1 run v2dv1_real_<cam>_<k>
#   renders         = v2dv1_renders_4000 (k = 0, horizontal band)
# DV1 predictions are reused by symlink (v2_dv1_eval.sh runs first). Per test set and training camera a curve.csv
# (mAP50 with two-level bootstrap interval per k), and per test set one bootstrap.csv of mix minus real alone at
# every k (where do the renders stop helping?). Restartable: weights and predictions that exist are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
REPO=$(pwd)
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
LOG=$WORK_ROOT/logs/v2_dv3b_eval; mkdir -p "$LOG"
TRAIN_CAMS="cam1 cam2 cam2b"
CAMS=${CAMS:-"1 2 2later 2b 2c ingang uitgang roeters crowd"}
ks() { case $1 in cam1) echo "10 50 100 200 500 1000 2000 4000";; cam2) echo "10 50 100 200 500 1000 2000";;
                  cam2b) echo "10 50 100 200 500 1000";; esac; }
echo "commit $(git rev-parse --short HEAD) start $(date)"

fetch() {   # run name -> 0 when best.pt is here
  local r=$1
  [ -f $M/$r/weights/best.pt ] && return 0
  ssh ws6 "awk 'END{exit !(NR>=51)}' lowview-work/models/runs/$r/results.csv" 2>/dev/null || return 1
  mkdir -p $M/$r/weights
  rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ 2>/dev/null
  rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ 2>/dev/null || { rm -rf $M/$r; return 1; }
}

# 1. weights from ws6 (DV3b runs only; DV1 runs are linked as predictions below)
W=(); C=()
for c in $TRAIN_CAMS; do for k in $(ks $c); do
  n=0
  for s in 0 1 2 3 4; do
    fetch v2dv3b_p9_4000_${c}_real${k}_yolo26n_s$s && { W+=(mix_${c}_${k}_s$s=$M/v2dv3b_p9_4000_${c}_real${k}_yolo26n_s$s/weights/best.pt); n=$((n + 1)); }
    if [ $k -lt 500 ]; then
      fetch v2dv3b_${c}_real${k}_yolo26n_s$s && W+=(real_${c}_${k}_s$s=$M/v2dv3b_${c}_real${k}_yolo26n_s$s/weights/best.pt)
    fi
  done
  [ $n -eq 5 ] && C+=(--compare mix_${c}_$k:real_${c}_$k)
done; done
rsync -a ws6:lowview-work/logs/v2_dv3b/val_pools.csv $LOG/ 2>/dev/null   # validation pools, for reference only
echo "$(date '+%m-%d %H:%M') ${#W[@]} DV3b weights, ${#C[@]} comparisons (flags)"

gt_of() { case $1 in 1) echo $L/data/eval/labels/export_countable.json;; 2) echo $L/data/eval/labels/export_cam2.json;;
  2later) echo $L/data/eval/labels/export_cam2later.json;; 2b) echo $L/data/eval/labels/export_cam2b.json;;
  2c|ingang|uitgang|roeters|crowd) echo $L/data/eval/labels/export_$1.json;; esac; }
# the four new test sets have boxes only (no visibility/recognisability), so only "full"
subs_of() { case $1 in 2c|ingang|uitgang|roeters|crowd) echo full;; *) echo full countable;; esac; }

for cam in $CAMS; do
  GT=$(gt_of $cam)
  R=data/eval/results_v2_dv3b_cam$cam
  D1=$L/data/eval/results_v2_dv1_cam$cam/preds
  mkdir -p $L/$R/preds
  for s in 0 1 2 3 4; do
    [ -d $D1/dv1_4000_renders_s$s ] || { echo "missing $D1/dv1_4000_renders_s$s (run v2_dv1_eval.sh first)"; exit 1; }
    ln -sfn $D1/dv1_4000_renders_s$s $L/$R/preds/renders_s$s
    for c in $TRAIN_CAMS; do for k in $(ks $c); do
      [ $k -ge 500 ] && [ -d $D1/dv1_${k}_real_${c}_s$s ] && ln -sfn $D1/dv1_${k}_real_${c}_s$s $L/$R/preds/real_${c}_${k}_s$s
    done; done
  done
  (cd $L && $REPO/$PY $REPO/eval/predict_runs.py --gt $GT --doc-root data --preds $R/preds --weights "${W[@]}") \
    >> $LOG/predict_cam$cam.log 2>&1 || { echo "predict cam$cam FAILED"; continue; }
  echo "$(date '+%m-%d %H:%M') predicted cam$cam"
  for sub in $(subs_of $cam); do
    F=""; [ $sub = countable ] && F=--countable
    mkdir -p $L/${R}_$sub
    for c in $TRAIN_CAMS; do
      (cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $R/preds \
        --series "renders + k real=mix_${c}_{n}" --series "k real alone=real_${c}_{n}" \
        --hline "renders alone (k = 0)=renders" --x $(ks $c) --out ${R}_$sub/curve_$c.csv) \
        > $LOG/curve_cam${cam}_${sub}_$c.log 2>&1 \
        && echo "$(date '+%m-%d %H:%M') curve cam$cam $sub $c" || echo "curve cam$cam $sub $c FAILED"
    done
    (cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $R/preds \
      "${C[@]}" --out ${R}_$sub/bootstrap.csv) > $LOG/boot_cam${cam}_$sub.log 2>&1 \
      && echo "$(date '+%m-%d %H:%M') bootstrap cam$cam $sub" || echo "bootstrap cam$cam $sub FAILED"
  done
done

# 2. one figure per training camera and subset: a panel per test set
title_of() { case $1 in 1) echo "Camera 1";; 2) echo "Camera 2";; 2later) echo "Camera 2, later days";;
  2b) echo "Camera 2b";; 2c) echo "Camera 2c";; ingang) echo "Store entrance";; uitgang) echo "Store exit";;
  roeters) echo "Roeterseiland";; crowd) echo "Crowded passages";; esac; }
for c in $TRAIN_CAMS; do for sub in full countable; do
  P=(); T=()
  for cam in 1 2 2later 2b 2c ingang uitgang roeters crowd; do
    f=$L/data/eval/results_v2_dv3b_cam${cam}_$sub/curve_$c.csv; [ -f $f ] || continue; P+=($f); T+=("$(title_of $cam)")
  done
  [ ${#P[@]} -gt 0 ] || continue
  $PY eval/curve_map.py --plot "${P[@]}" --titles "${T[@]}" --xlabel "real frames of $c (k)" \
    --png $L/data/eval/v2_dv3b_${c}_$sub.png > $LOG/plot_${c}_$sub.log 2>&1 && echo "$(date '+%m-%d %H:%M') plot $c $sub"
done; done

# 3. table: mix minus real alone per k and test set, 95% interval; * = interval excludes 0
$PY - "$L/data/eval" 1 2 2later 2b 2c ingang uitgang roeters crowd > $L/data/eval/v2_dv3b_summary.md <<'EOF'
import csv, sys
from pathlib import Path
root, cams = Path(sys.argv[1]), sys.argv[2:]
for sub in ["full", "countable"]:
    res = {}
    for cam in cams:
        f = root / f"results_v2_dv3b_cam{cam}_{sub}" / "bootstrap.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(f.open()):
            _, c, k = r["A"].split("_")
            star = "*" if float(r["ci_low"]) > 0 or float(r["ci_high"]) < 0 else " "
            res.setdefault((c, int(k)), {})[cam] = (float(r["diff"]), f"{r['mean_A']}/{r['mean_B']} {r['diff']} [{r['ci_low']}, {r['ci_high']}]{star}")
    if not res:
        continue
    print(f"## mAP50 {sub}: (renders + k real) minus (k real alone); cells: mix/alone diff [95% interval], * = excludes 0\n")
    print("| train cam | k | " + " | ".join(f"cam {c}" for c in cams) + " | mean diff |")
    print("|---" * (len(cams) + 3) + "|")
    for (c, k) in sorted(res):
        v = res[(c, k)]
        mean = sum(x[0] for x in v.values()) / len(v)
        print(f"| {c} | {k} | " + " | ".join(v.get(x, (0, ""))[1] for x in cams) + f" | {mean:+.3f} |")
    print()
EOF
echo "$(date '+%m-%d %H:%M') summary $L/data/eval/v2_dv3b_summary.md"
echo "$(date '+%m-%d %H:%M') done"
