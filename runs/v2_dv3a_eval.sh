#!/bin/bash
# Testing of DV3a v2 (runs/v2_dv3a.sh on ws6) on the Mac: 1000 training images with 0-100% renders, the rest real
# frames of one camera (cam1, cam2, cam2b), on all labelled test sets.
# Conditions in the preds folder per test set: r_<cam>_<n> with n = number of renders out of 1000:
#   n = 100 200 500 800 900  -> v2dv3a_p9_<n>_<cam>_real<1000-n>  (trained by v2_dv3a.sh)
#   n = 0                    -> DV1 v2dv1_real_<cam>_1000 (linked)
#   n = 1000                 -> DV1 v2dv1_renders_1000 (linked; the same for every camera)
# Per test set: curve.csv (mAP50 per share, one series per camera, two-level bootstrap interval) and bootstrap.csv
# (every share minus 0% renders, per camera). Restartable: weights and predictions that exist are skipped.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
REPO=$(pwd)
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
LOG=$WORK_ROOT/logs/v2_dv3a_eval; mkdir -p "$LOG"
TRAIN_CAMS="cam1 cam2 cam2b"
SHARES="100 200 500 800 900"
CAMS=${CAMS:-"1 2 2later 2b 2c ingang uitgang roeters crowd"}
echo "commit $(git rev-parse --short HEAD) start $(date)"

W=(); C=()
for c in $TRAIN_CAMS; do for n in $SHARES; do
  k=0
  for s in 0 1 2 3 4; do
    r=v2dv3a_p9_${n}_${c}_real$((1000 - n))_yolo26n_s$s
    if [ ! -f $M/$r/weights/best.pt ]; then
      ssh ws6 "awk 'END{exit !(NR>=51)}' lowview-work/models/runs/$r/results.csv" 2>/dev/null || continue
      mkdir -p $M/$r/weights
      rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ 2>/dev/null
      rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ 2>/dev/null || { rm -rf $M/$r; continue; }
    fi
    W+=(r_${c}_${n}_s$s=$M/$r/weights/best.pt); k=$((k + 1))
  done
  [ $k -eq 5 ] && C+=(--compare r_${c}_$n:r_${c}_0)
done; C+=(--compare r_${c}_1000:r_${c}_0); done
rsync -a ws6:lowview-work/logs/v2_dv3a/val_pools.csv $LOG/ 2>/dev/null   # validation pools, for reference only
echo "$(date '+%m-%d %H:%M') ${#W[@]} DV3a weights"

gt_of() { case $1 in 1) echo $L/data/eval/labels/export_countable.json;; 2) echo $L/data/eval/labels/export_cam2.json;;
  2later) echo $L/data/eval/labels/export_cam2later.json;; 2b) echo $L/data/eval/labels/export_cam2b.json;;
  2c|ingang|uitgang|roeters|crowd) echo $L/data/eval/labels/export_$1.json;; esac; }
subs_of() { case $1 in 2c|ingang|uitgang|roeters|crowd) echo full;; *) echo full countable;; esac; }

for cam in $CAMS; do
  GT=$(gt_of $cam)
  R=data/eval/results_v2_dv3a_cam$cam
  D1=$L/data/eval/results_v2_dv1_cam$cam/preds
  mkdir -p $L/$R/preds
  for s in 0 1 2 3 4; do
    for c in $TRAIN_CAMS; do
      for x in dv1_1000_real_${c}_s$s dv1_1000_renders_s$s; do
        [ -d $D1/$x ] || { echo "missing $D1/$x (run v2_dv1_eval.sh first)"; exit 1; }
      done
      ln -sfn $D1/dv1_1000_real_${c}_s$s $L/$R/preds/r_${c}_0_s$s
      ln -sfn $D1/dv1_1000_renders_s$s $L/$R/preds/r_${c}_1000_s$s
    done
  done
  (cd $L && $REPO/$PY $REPO/eval/predict_runs.py --gt $GT --doc-root data --preds $R/preds --weights "${W[@]}") \
    >> $LOG/predict_cam$cam.log 2>&1 || { echo "predict cam$cam FAILED"; continue; }
  echo "$(date '+%m-%d %H:%M') predicted cam$cam"
  for sub in $(subs_of $cam); do
    F=""; [ $sub = countable ] && F=--countable
    mkdir -p $L/${R}_$sub
    S=(); for c in $TRAIN_CAMS; do S+=(--series "renders + real $c=r_${c}_{n}"); done
    (cd $L && $REPO/$PY $REPO/eval/curve_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $R/preds \
      "${S[@]}" --x 0 $SHARES 1000 --out ${R}_$sub/curve.csv) > $LOG/curve_cam${cam}_$sub.log 2>&1 \
      && echo "$(date '+%m-%d %H:%M') curve cam$cam $sub" || echo "curve cam$cam $sub FAILED"
    (cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $R/preds \
      "${C[@]}" --out ${R}_$sub/bootstrap.csv) > $LOG/boot_cam${cam}_$sub.log 2>&1 \
      && echo "$(date '+%m-%d %H:%M') bootstrap cam$cam $sub" || echo "bootstrap cam$cam $sub FAILED"
  done
done

title_of() { case $1 in 1) echo "Camera 1";; 2) echo "Camera 2";; 2later) echo "Camera 2, later days";;
  2b) echo "Camera 2b";; 2c) echo "Camera 2c";; ingang) echo "Store entrance";; uitgang) echo "Store exit";;
  roeters) echo "Roeterseiland";; crowd) echo "Crowded passages";; esac; }
for sub in full countable; do
  P=(); T=()
  for cam in 1 2 2later 2b 2c ingang uitgang roeters crowd; do
    f=$L/data/eval/results_v2_dv3a_cam${cam}_$sub/curve.csv; [ -f $f ] || continue; P+=($f); T+=("$(title_of $cam)")
  done
  [ ${#P[@]} -gt 0 ] || continue
  $PY eval/curve_map.py --plot "${P[@]}" --titles "${T[@]}" --xlabel "renders out of 1000 training images" \
    --xscale linear --png $L/data/eval/v2_dv3a_$sub.png > $LOG/plot_$sub.log 2>&1 && echo "$(date '+%m-%d %H:%M') plot $sub"
done

# table: share minus 0% renders (1000 real) per camera and test set; * = interval excludes 0
$PY - "$L/data/eval" 1 2 2later 2b 2c ingang uitgang roeters crowd > $L/data/eval/v2_dv3a_summary.md <<'EOF'
import csv, sys
from pathlib import Path
root, cams = Path(sys.argv[1]), sys.argv[2:]
for sub in ["full", "countable"]:
    res = {}
    for cam in cams:
        f = root / f"results_v2_dv3a_cam{cam}_{sub}" / "bootstrap.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(f.open()):
            _, c, n = r["A"].split("_")
            star = "*" if float(r["ci_low"]) > 0 or float(r["ci_high"]) < 0 else " "
            res.setdefault((c, int(n)), {})[cam] = (float(r["diff"]), f"{r['mean_A']}/{r['mean_B']} {r['diff']} [{r['ci_low']}, {r['ci_high']}]{star}")
    if not res:
        continue
    print(f"## mAP50 {sub}: share minus 0% renders (1000 real of that camera); cells: share/0% diff [95% interval], * = excludes 0\n")
    print("| train cam | renders of 1000 | " + " | ".join(f"cam {c}" for c in cams) + " | mean diff |")
    print("|---" * (len(cams) + 3) + "|")
    for (c, n) in sorted(res):
        v = res[(c, n)]
        mean = sum(x[0] for x in v.values()) / len(v)
        print(f"| {c} | {n} | " + " | ".join(v.get(x, (0, ""))[1] for x in cams) + f" | {mean:+.3f} |")
    print()
EOF
echo "$(date '+%m-%d %H:%M') summary $L/data/eval/v2_dv3a_summary.md"
echo "$(date '+%m-%d %H:%M') done"
