#!/bin/bash
# Testing of DV2 v2 (runs/v2_dv2_render.sh + v2_dv2_train.sh on ws6) on the Mac, on the labelled test sets:
# camera 1, camera 2, camera 2 later days, camera 2b. Every ablation variant (v2abl_<c>, 4000 renders, 5 seeds) is
# compared with pilot 9 trained the same way (v2dv1_renders_4000 from DV1; its predictions are reused from
# results_v2_dv1_cam*/preds, so v2_dv1_eval.sh runs first). Since 19 Nov also the four new test sets (2c, store
# entrance/exit, Roeterseiland; full only), and since 20 Nov the crowded-passages set (crowd, 120 frames; full only).
# Per test set, full and countable shoes: a two-level bootstrap (seeds and test images) of variant minus pilot 9
# (eval/bootstrap_map.py -> bootstrap.csv), then one summary table over all test sets (summary.md).
# Restartable: weights and predictions that exist are skipped; variants with fewer than 5 finished seeds are left
# out of this pass (e.g. crowd while it still trains) and picked up by a rerun.
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
REPO=$(pwd)
PY=baselines/.venv/bin/python
L=${LABELING:-../labeling}
M=$WORK_ROOT/models/runs
LOG=$WORK_ROOT/logs/v2_dv2_eval; mkdir -p "$LOG"
VARIANTS="fixed_camera one_shoe fixed_lighting fixed_floor no_distractors closed_only no_noise no_blur no_bikes no_look
  no_swing no_layout crowd"
CAMS=${CAMS:-"1 2 2later 2b 2c ingang uitgang roeters crowd"}
echo "commit $(git rev-parse --short HEAD) start $(date)"

# 1. weights of finished runs from ws6
W=(); DONE=()
for c in $VARIANTS; do
  n=0
  for s in 0 1 2 3 4; do
    r=v2abl_${c}_yolo26n_s$s
    if [ ! -f $M/$r/weights/best.pt ]; then
      ssh ws6 "awk 'END{exit !(NR>=51)}' lowview-work/models/runs/$r/results.csv" 2>/dev/null || continue
      mkdir -p $M/$r/weights
      rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ 2>/dev/null
      rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ 2>/dev/null || { rm -rf $M/$r; continue; }
    fi
    W+=(abl_${c}_s$s=$M/$r/weights/best.pt); n=$((n + 1))
  done
  if [ $n -eq 5 ]; then DONE+=($c); else echo "$(date '+%m-%d %H:%M') $c: $n of 5 runs finished, left out"; fi
done
echo "$(date '+%m-%d %H:%M') complete variants: ${DONE[*]}"
# crowd control (runs/v2_dv2_control.sh): pilot 9 on 11,514 renders, as many shoe boxes as crowd
CTL=0
for s in 0 1 2 3 4; do
  r=v2ctl_p9box11514_yolo26n_s$s
  if [ ! -f $M/$r/weights/best.pt ]; then
    ssh ws6 "awk 'END{exit !(NR>=51)}' lowview-work/models/runs/$r/results.csv" 2>/dev/null || continue
    mkdir -p $M/$r/weights
    rsync -a "ws6:lowview-work/models/runs/$r/results.csv" "ws6:lowview-work/models/runs/$r/train_info.json" $M/$r/ 2>/dev/null
    rsync -a "ws6:lowview-work/models/runs/$r/weights/best.pt" $M/$r/weights/ 2>/dev/null || { rm -rf $M/$r; continue; }
  fi
  W+=(ctl_p9box_s$s=$M/$r/weights/best.pt); CTL=$((CTL + 1))
done
echo "$(date '+%m-%d %H:%M') crowd control: $CTL of 5 runs finished"

gt_of() { case $1 in 1) echo $L/data/eval/labels/export_countable.json;; 2) echo $L/data/eval/labels/export_cam2.json;;
  2later) echo $L/data/eval/labels/export_cam2later.json;; 2b) echo $L/data/eval/labels/export_cam2b.json;;
  2c|ingang|uitgang|roeters|crowd) echo $L/data/eval/labels/export_$1.json;; esac; }
# the four new test sets (labelled 19 Nov in project 9, label_config.xml) have boxes only, no visibility or
# recognisability, so "countable" equals "full" there and is not computed
subs_of() { case $1 in 2c|ingang|uitgang|roeters|crowd) echo full;; *) echo full countable;; esac; }

for cam in $CAMS; do
  GT=$(gt_of $cam)
  R=data/eval/results_v2_dv2_cam$cam
  mkdir -p $L/$R/preds
  # pilot 9 = DV1 renders at 4000, already predicted by v2_dv1_eval.sh
  for s in 0 1 2 3 4; do
    src=$L/data/eval/results_v2_dv1_cam$cam/preds/dv1_4000_renders_s$s
    [ -d "$src" ] || { echo "missing $src (run v2_dv1_eval.sh first)"; exit 1; }
    ln -sfn "$src" $L/$R/preds/p9_s$s
  done
  (cd $L && $REPO/$PY $REPO/eval/predict_runs.py --gt $GT --doc-root data --preds $R/preds --weights "${W[@]}") \
    >> $LOG/predict_cam$cam.log 2>&1 || { echo "predict cam$cam FAILED"; continue; }
  echo "$(date '+%m-%d %H:%M') predicted cam$cam"
  C=(); for c in "${DONE[@]}"; do C+=(--compare abl_$c:p9); done
  if [ $CTL -eq 5 ]; then
    C+=(--compare ctl_p9box:p9)
    [[ " ${DONE[*]} " == *" crowd "* ]] && C+=(--compare abl_crowd:ctl_p9box)
  fi
  for sub in $(subs_of $cam); do
    F=""; [ $sub = countable ] && F=--countable
    mkdir -p $L/${R}_$sub
    (cd $L && $REPO/$PY $REPO/eval/bootstrap_map.py --gt $GT --doc-root data --ignore-label foot $F --preds $R/preds \
      "${C[@]}" --out ${R}_$sub/bootstrap.csv) > $LOG/boot_cam${cam}_$sub.log 2>&1 \
      && echo "$(date '+%m-%d %H:%M') bootstrap cam$cam $sub" || echo "bootstrap cam$cam $sub FAILED"
  done
done

# 2. one table: variant minus pilot 9 per test set, 95% interval; * = interval excludes 0
$PY - "$L/data/eval" 1 2 2later 2b 2c ingang uitgang roeters crowd > $L/data/eval/v2_dv2_summary.md <<'EOF'
import csv, sys
from pathlib import Path
root, cams = Path(sys.argv[1]), sys.argv[2:]
for sub in ["full", "countable"]:
    res, p9 = {}, {}
    for cam in cams:
        f = root / f"results_v2_dv2_cam{cam}_{sub}" / "bootstrap.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(f.open()):
            v = r["A"].removeprefix("abl_").replace("ctl_p9box", "control: p9 at crowd's box count")
            if r["B"] != "p9":   # e.g. crowd minus the control
                v = f"{v} minus control"
            star = "*" if float(r["ci_low"]) > 0 or float(r["ci_high"]) < 0 else " "
            res.setdefault(v, {})[cam] = (float(r["diff"]), f"{r['diff']} [{r['ci_low']}, {r['ci_high']}]{star}")
            if r["B"] == "p9":
                p9[cam] = r["mean_B"]
    print(f"## mAP50 {sub}: variant minus pilot 9 (95% bootstrap interval; * = excludes 0)\n")
    print("| variant | " + " | ".join(f"cam {c}" for c in cams) + " | mean |")
    print("|---" * (len(cams) + 2) + "|")
    print("| pilot 9 (mAP50) | " + " | ".join(p9.get(c, "") for c in cams) + " | |")
    order = sorted(res, key=lambda v: -sum(x[0] for x in res[v].values()) / len(res[v]))
    for v in order:
        cells = [res[v].get(c, (0, ""))[1] for c in cams]
        mean = sum(x[0] for x in res[v].values()) / len(res[v])
        print(f"| {v} | " + " | ".join(cells) + f" | {mean:+.3f} |")
    print()
EOF
echo "$(date '+%m-%d %H:%M') summary $L/data/eval/v2_dv2_summary.md"
echo "$(date '+%m-%d %H:%M') done"
