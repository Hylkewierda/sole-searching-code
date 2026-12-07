#!/usr/bin/env bash
# E3 of sub-question 4 on the Mac:
#   bash runs/reid_real_pairs.sh <train dir> <test dir>
# <train dir>: store run with the 85 hand-matched pairs of 3-5 Nov (…/reid_store/2026-11-05)
# <test dir>:  the blind-labelled 6-9 Nov (…/reid_store/2026-11-10)
# 30 runs, crop D, 150 updates each: "real" starts from DINOv2, "mix" from M3 on the v1 renders of the same seed;
# n = 20, 40, 85 pairs, seeds 0-4. Then reid/real_pairs.py scores everything on the test days.
# Real crops stay on this Mac; the M3 starting points come from ws6. Finished runs are skipped on a restart.
set -u
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
PY=baselines/.venv/bin/python
train=${1:-}; test=${2:-}
[ -f "$train/run/matches.json" ] && [ -f "$test/run/matches.json" ] || { sed -n 2,7p "$0"; exit 1; }
M=$WORK_ROOT/models
mkdir -p "$M/reid_e3"
for s in 0 1 2 3 4; do
  init=$M/reid_v1/m3_D_s$s/model.pt
  [ -f "$init" ] || { echo "missing $init"; exit 1; }
  for n in 20 40 85; do
    for kind in real mix; do
      out=$M/reid_e3/${kind}_D_n${n}_s$s
      [ -f "$out/model.pt" ] && continue
      extra=(); [ $kind = mix ] && extra=(--init "$init")
      echo "$(date +%H:%M) $kind n=$n seed $s"
      $PY -m reid.train --real-pairs "$train/run" --n-pairs $n ${extra[@]+"${extra[@]}"} --updates 150 --crop D --seed $s \
        --out "$out" > "$out.log" 2>&1 || { echo "FAILED: $out (see $out.log)"; exit 1; }
    done
  done
done
$PY -m reid.real_pairs "$test/run" --models "$M" --per-minute-from "$train/run/eval/time_weight.json" > /dev/null || exit 1
git rev-parse --short HEAD > "$test/run/eval/real_pairs_commit.txt"
echo "done: $test/run/eval/real_pairs.md"
