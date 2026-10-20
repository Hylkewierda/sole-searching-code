#!/bin/bash
# Re-evaluate older models on the current labels (15 Oct, with countable attributes and the set-up-day
# fixes) and evaluate them on camera 2. No training.
#   A  camera 1, from saved predictions: pilots 1-7 + Flying Shoes (seed 0), pilot 8 (3 seeds),
#      ablation (5 x 3), pilot 9 as reference; full set and countable shoes
#   B  camera 2, ablation (weights local); full set and countable shoes
#   C  camera 2, pilots 1-8 + Flying Shoes (weights only on the share; waits until it is mounted)
cd "$(dirname "$0")/.." || exit 1
source ./env.sh || exit 1
REPO=$(pwd); PY=$REPO/baselines/.venv/bin/python; EV=$REPO/eval/evaluate.py
L=${LABELING:-../labeling}; E=$L/data/eval
LOG=$WORK_ROOT/logs/backfill; mkdir -p $LOG
step() { echo "$(date '+%m-%d %H:%M') start $1"; shift; if "$@"; then echo "$(date '+%m-%d %H:%M') ok"; else echo "$(date '+%m-%d %H:%M') FAILED ($?)"; fi; }
ev() { (cd $L && $PY $EV --doc-root data --ignore-label foot "$@"); }
echo "commit $(git rev-parse --short HEAD) start $(date)"
G1=$E/labels/export_countable.json; G2=$E/labels/export_cam2.json
# --- A: camera 1 from saved predictions
A=()
for m in p1sel p2sel p3sel p4sel p5sel p6sel p7sel fssel; do A+=(--pred ${m}_s0=$E/results_reselect/preds/$m/predictions.json); done
for s in 0 1 2; do
  A+=(--pred p8_s$s=$E/results_p9/preds/pilot8sel_s$s/predictions.json --pred p9_s$s=$E/results_p9/preds/pilot9sel_s$s/predictions.json)
  for c in no_look no_layout no_swing no_blur no_bikes; do A+=(--pred abl_${c}_s$s=$E/results_ablation/preds/${c}_s$s/predictions.json); done
done
step A_cam1_full sh -c "cd $L && $PY $EV --doc-root data --ignore-label foot --gt $G1 --out data/eval/results_backfill_cam1_full --dataset-name lowview-backfill-cam1-full ${A[*]} > $LOG/A_full.log 2>&1"
step A_cam1_countable sh -c "cd $L && $PY $EV --doc-root data --ignore-label foot --countable --gt $G1 --out data/eval/results_backfill_cam1_countable --dataset-name lowview-backfill-cam1-countable ${A[*]} > $LOG/A_countable.log 2>&1"
# --- B: ablation on camera 2 (local weights)
B=()
for s in 0 1 2; do for c in no_look no_layout no_swing no_blur no_bikes; do B+=(--pred abl_${c}_s$s=$WORK_ROOT/models/runs/abl_${c}_yolo26n_s$s/weights/best.pt); done
  B+=(--pred p9_s$s=$E/results_cam2_full/preds/p9_s$s/predictions.json); done
step B_cam2_full sh -c "cd $L && $PY $EV --doc-root data --ignore-label foot --gt $G2 --out data/eval/results_abl_cam2_full --dataset-name lowview-abl-cam2-full ${B[*]} > $LOG/B_full.log 2>&1"
B2=(); for s in 0 1 2; do for c in no_look no_layout no_swing no_blur no_bikes; do B2+=(--pred abl_${c}_s$s=$E/results_abl_cam2_full/preds/abl_${c}_s$s/predictions.json); done
  B2+=(--pred p9_s$s=$E/results_cam2_full/preds/p9_s$s/predictions.json); done
step B_cam2_countable sh -c "cd $L && $PY $EV --doc-root data --ignore-label foot --countable --gt $G2 --out data/eval/results_abl_cam2_countable --dataset-name lowview-abl-cam2-countable ${B2[*]} > $LOG/B_countable.log 2>&1"
# --- C: pilots 1-8 + Flying Shoes on camera 2 (weights on the share)
R=$DATA_ROOT/models/runs
until [ -r $R/reselect_p1_yolo26n_s0/weights/best.pt ]; do echo "$(date '+%m-%d %H:%M') waiting for the share (eduVPN)"; sleep 300; done
C=()
for p in 1 2 3 4 5 6 7; do C+=(--pred p${p}sel_s0=$R/reselect_p${p}_yolo26n_s0/weights/best.pt); done
C+=(--pred fssel_s0=$R/reselect_fs_yolo26n_s0/weights/best.pt)
for s in 0 1 2; do C+=(--pred p8_s$s=$R/v1_pilot500_v8_valreal_yolo26n_s$s/weights/best.pt --pred p9_s$s=$E/results_cam2_full/preds/p9_s$s/predictions.json); done
step C_cam2_full sh -c "cd $L && $PY $EV --doc-root data --ignore-label foot --gt $G2 --out data/eval/results_pilots_cam2_full --dataset-name lowview-pilots-cam2-full ${C[*]} > $LOG/C_full.log 2>&1"
C2=(); for a in "${C[@]}"; do if [[ $a == *=* ]]; then n=${a%%=*}; [[ $n == p9_s* ]] && C2+=("$a") || C2+=("$n=$E/results_pilots_cam2_full/preds/$n/predictions.json"); else C2+=("$a"); fi; done
step C_cam2_countable sh -c "cd $L && $PY $EV --doc-root data --ignore-label foot --countable --gt $G2 --out data/eval/results_pilots_cam2_countable --dataset-name lowview-pilots-cam2-countable ${C2[*]} > $LOG/C_countable.log 2>&1"
echo "done $(date)" > $LOG/backfill.done
