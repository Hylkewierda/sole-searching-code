#!/usr/bin/env bash
# Re-identification methods on the v2 passages (research question 4) on the workstation, 3 Nov 2026.
# Waits until runs/render_reid_v2.sh is done. Two test sets, each in its own folder:
#   eval/reid_v2_clothes  clothes-only test (20 sites; site k is v1 test site k with only trousers and socks
#                         changed), so against eval/reid_v1 it shows what realistic clothes do to each method.
#   eval/reid_v2          v2 test (40 sites: shoe colour variants, same-model identities, leg control).
# On both: M0 and M1 with all four crops; the v1 M3 models (models/reid_v1, crops A and D, 5 seeds; names m3_*);
# M3 trained on the v2 train split with the same settings (models/reid_v2; names m3v2_*). Cheap evaluations
# first, then the 10 trainings. Then reid/collect.py per folder (summary.md). ws6 has no internet:
# HF_HUB_OFFLINE=1. Finished steps are skipped, so the script can be restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
export HF_HUB_OFFLINE=1
PY=baselines/.venv/bin/python
R=$WORK_ROOT/renders
M1=$WORK_ROOT/models/reid_v1
M2=$WORK_ROOT/models/reid_v2
LOG=$WORK_ROOT/logs/reid_v2_methods; mkdir -p "$LOG" "$M2"
TESTS="reid_v2_clothes_test:reid_v2_clothes reid_v2_test:reid_v2"   # render folder : eval folder
while [ ! -f "$WORK_ROOT/logs/reid_v2/reid_v2.done" ]; do sleep 300; done
echo "commit $(git rev-parse --short HEAD) start $(date)"

step() {   # name, file that marks the step done, command...
  local name=$1 done_file=$2; shift 2
  [ -f "$done_file" ] && { echo "$(date '+%m-%d %H:%M') skip $name"; return; }
  echo "$(date '+%m-%d %H:%M') start $name"
  "$@" > "$LOG/$name.log" 2>&1 && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
}

evaluate_m3() {   # eval folder, render folder, tag (m3 | m3v2), model folder
  local folder=$1 set=$2 tag=$3 dir=$4 crop s n
  for crop in A D; do
    for s in 0 1 2 3 4; do
      n=${tag}_${crop}_s$s
      [ -f "$dir/$n/model.pt" ] && step ${folder}_eval_$n "$WORK_ROOT/eval/$folder/results_$n.json" \
        $PY -m reid.evaluate "$R/$set" --method m1 --weights "$dir/$n/model.pt" --crops $crop --name $n \
        --out "$WORK_ROOT/eval/$folder"
    done
  done
}

for t in $TESTS; do
  IFS=: read set folder <<< "$t"
  mkdir -p "$WORK_ROOT/eval/$folder"
  for m in m0 m1; do
    step ${folder}_eval_$m "$WORK_ROOT/eval/$folder/results_$m.json" \
      $PY -m reid.evaluate "$R/$set" --method $m --crops A B C D --out "$WORK_ROOT/eval/$folder"
  done
  evaluate_m3 $folder $set m3 "$M1"
done
for crop in A D; do
  for s in 0 1 2 3 4; do
    n=m3v2_${crop}_s$s
    step train_$n "$M2/$n/model.pt" $PY -m reid.train "$R/reid_v2_train" --crop $crop --seed $s --out "$M2/$n"
  done
done
for t in $TESTS; do
  IFS=: read set folder <<< "$t"
  evaluate_m3 $folder $set m3v2 "$M2"
  $PY -m reid.collect "$WORK_ROOT/eval/$folder" > "$WORK_ROOT/eval/$folder/summary.md" 2> "$LOG/collect_$folder.log"
  echo "$(date '+%m-%d %H:%M') $folder: $(ls "$WORK_ROOT/eval/$folder"/results_*.json | wc -l) result files"
done
echo "done $(date)" > "$LOG/reid_v2_methods.done"
echo "$(date '+%m-%d %H:%M') done"
