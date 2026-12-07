#!/usr/bin/env bash
# Is the score of the first 8 sites in runs/reid_sites_curve.sh about having few sites, or about those 8 sites? M3 on
# four other groups of 8 of the 60 v1 sites on the workstation, 6 Nov 2026: sites 8-15, 16-23, 24-31 and 32-39,
# crops A and D, 5 seeds. Every run takes 300 updates like the first 8 sites: a group of 58 to 63 identities has 3
# steps per epoch, 64 to 79 has 4. Every model is scored here on the v1 test split; the real pairs stay on the Mac
# (reid/real_curve.py). ws6 has no internet: HF_HUB_OFFLINE=1. Finished steps are skipped, so the script can be
# restarted. Run inside tmux.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
export HF_HUB_OFFLINE=1
PY=baselines/.venv/bin/python
R=$WORK_ROOT/renders
OUT=$WORK_ROOT/eval/reid_v1_sites
M=$WORK_ROOT/models/reid_v1_sites
LOG=$WORK_ROOT/logs/reid_v1_sites_groups; mkdir -p "$LOG" "$OUT" "$M"
echo "commit $(git rev-parse --short HEAD) start $(date)"

step() {   # name, file that marks the step done, command...
  local name=$1 done_file=$2; shift 2
  [ -f "$done_file" ] && { echo "$(date '+%m-%d %H:%M') skip $name"; return; }
  echo "$(date '+%m-%d %H:%M') start $name"
  "$@" > "$LOG/$name.log" 2>&1 && echo "$(date '+%m-%d %H:%M') ok $name" || echo "$(date '+%m-%d %H:%M') FAILED $name"
}

for group in "8 75" "16 75" "24 100" "32 100"; do
  read -r skip epochs <<< "$group"
  for crop in A D; do
    for s in 0 1 2 3 4; do
      n=m3_${crop}_n8k${skip}_s$s
      step train_$n "$M/$n/model.pt" $PY -m reid.train "$R/reid_v1_train" --crop $crop --seed $s --sites 8 \
        --skip-sites $skip --epochs $epochs --out "$M/$n"
      [ -f "$M/$n/model.pt" ] && step eval_$n "$OUT/results_$n.json" $PY -m reid.evaluate "$R/reid_v1_test" \
        --method m1 --weights "$M/$n/model.pt" --crops $crop --name $n --out "$OUT"
    done
  done
done
$PY -m reid.collect "$OUT" > "$OUT/summary.md" 2> "$LOG/collect.log"
touch "$LOG/done"
echo "$(date '+%m-%d %H:%M') done: $(ls "$OUT"/results_*.json | wc -l) result files"
