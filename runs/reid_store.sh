#!/usr/bin/env bash
# Real test of research question 4 on the Mac, 3 Nov 2026: the same walker at the entrance and the exit camera.
#   bash runs/reid_store.sh passages <dir>   # <dir>/clips_in, <dir>/clips_out -> passages and crops in <dir>/run
#   python -m reid.match_tool serve <dir>/run   (or: log <dir>/run walks.csv) -> <dir>/run/matches.json
#   bash runs/reid_store.sh eval <dir>       # every method -> <dir>/run/eval/summary.md
#   bash runs/reid_store.sh final <dir> <dev dir>   # new days: eval + checks + sites + time, weight from <dev dir>
# Passages: reid/clips.py --one-walker (walkers come one at a time, as in the volunteer protocol; clips with people
# walking together need reid.clips without it) with the detector of 4000 renders + 1000 real camera-2 frames. Eval: reid/real_eval.py,
# M0 and M1 with crops A and D, and M3 trained on the v1 and the v2 renders (crops A and D, 5 seeds; models
# without weights are skipped). Weights come from ws6; no real data goes there. Clips and crops stay on this Mac.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
DET=${DET:-$WORK_ROOT/models/runs/final_mix_p9_4000_cam2_real1000_yolo26n_s0/weights/best.pt}
cmd=${1:-}; dir=${2:-}
[ -n "$cmd" ] && [ -d "$dir" ] || { sed -n 2,6p "$0"; exit 1; }
case $cmd in
  passages)
    $PY -m reid.clips --camera in "$dir/clips_in" --camera out "$dir/clips_out" --weights "$DET" --out "$dir/run" --one-walker || exit 1
    echo "next: python -m reid.match_tool serve $dir/run; delete the clips once the crops and labels are checked" ;;
  eval)
    [ -f "$dir/run/matches.json" ] || { echo "no labels yet: python -m reid.match_tool serve $dir/run"; exit 1; }
    for m in m0 m1; do $PY -m reid.real_eval "$dir/run" --method $m --crops A D > /dev/null || exit 1; done
    for v in 1 2; do
      tag=m3; [ $v = 2 ] && tag=m3v2
      for crop in A D; do for s in 0 1 2 3 4; do
        n=${tag}_${crop}_s$s; w=$WORK_ROOT/models/reid_v$v/$n/model.pt
        [ -f "$w" ] || { mkdir -p "$(dirname "$w")"; rsync -a "ws6:lowview-work/models/reid_v$v/$n/model.pt" "$w" 2>/dev/null; }
        [ -f "$w" ] || { rmdir "$(dirname "$w")" 2>/dev/null; echo "skip $n (not trained yet)"; continue; }
        $PY -m reid.real_eval "$dir/run" --method m1 --weights "$w" --crops $crop --name $n > /dev/null || exit 1
      done; done
    done
    $PY -m reid.collect "$dir/run/eval" > "$dir/run/eval/summary.md" && cat "$dir/run/eval/summary.md" ;;
  final)
    # Fixed before the new days were labelled (8 Nov 2026): every result below on a test set that played no part
    # in any choice; the only thing taken from the development set is the weight of time (reid/real_time.py).
    dev=${3:-}; tw=$dev/run/eval/time_weight.json
    [ -f "$tw" ] || { echo "no weight of time yet: $PY -m reid.real_time $dev/run --models \$WORK_ROOT/models"; exit 1; }
    [ "$(cd "$dir" && pwd -P)" != "$(cd "$dev" && pwd -P)" ] || { echo "the test set can't be the development set"; exit 1; }
    bash "$0" eval "$dir" > /dev/null || exit 1
    for m in real_checks real_curve; do $PY -m reid.$m "$dir/run" --models "$WORK_ROOT/models" > /dev/null || exit 1; done
    $PY -m reid.real_time "$dir/run" --models "$WORK_ROOT/models" --per-minute-from "$tw" > /dev/null || exit 1
    { echo "commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- reid runs || echo ' + uncommitted changes')"
      echo "weight of time from $tw"; date; } > "$dir/run/eval/final_run.txt"
    echo "done: $dir/run/eval/{summary,checks,sites_curve,time}.md" ;;
  *) sed -n 2,6p "$0"; exit 1 ;;
esac
