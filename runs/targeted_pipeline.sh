#!/usr/bin/env bash
# Targeted renders for the lower-body recall goal (5 Dec 2026): p9_crowd_visor + far people (distance 0.5-8 m) and
# p9_crowd_visor + people at the image edge (bearing_margin 1.6), 2000 scenes = 4000 images each (scenes 0-1999, as
# visor_v1). Images where a chin falls in the lit rows are left out (visor-aware head check). Then train
# all real pool frames (8684) + 4000 renders per variant, same recipe as the curve, compared with
# v2person_visor_k8684 (one factor each). Seed 0 of both variants first, so a model is ready early; then seeds 1-2.
# Usage: runs/targeted_pipeline.sh   (in tmux)
set -u
export WORK_ROOT=$HOME/lowview-work
cd "$(dirname "$0")/.." || exit 1
source ./env.sh >/dev/null || exit 1
export WORK_ROOT=$HOME/lowview-work
W=$WORK_ROOT; LOG=$W/logs/targeted; mkdir -p "$LOG"
PY=./baselines/.venv/bin/python
D=$W/datasets; T=$D/train_sets; VAL=$D/person_real/val_select.txt
echo "commit $(git rev-parse --short HEAD) start $(date)"

render_lane() {   # variant, lane (1000 scenes)
  local v=$1 lane=$2 cfg=configs/ablation/p9_crowd_visor_$1.yaml out=visor_targeted/$1
  local start=$((1000 * lane))
  for first in $(seq $start 100 $((start + 900))); do
    local last_img=$(printf "%06d" $(( 2 * (first + 99) + 1 )))
    for attempt in 1 2 3; do
      [ -f "$W/renders/$out/labels_dog/$last_img.txt" ] && break
      echo "$(date '+%m-%d %H:%M') $v block $first (attempt $attempt)"
      bproc generator/scene_v1.py "$cfg" "$out" --first-scene "$first" --num-scenes 100 \
        > "$LOG/${v}_block_$first.log" 2>&1 || sleep 30
    done
    [ -f "$W/renders/$out/labels_dog/$last_img.txt" ] || { echo "$v block $first FAILED"; return 1; }
  done
}

for v in far edge; do
  if [ ! -f "$LOG/$v.rendered" ]; then
    render_lane $v 0 & p0=$!; render_lane $v 1 & p1=$!
    wait $p0 && wait $p1 && date > "$LOG/$v.rendered" || { echo "render $v FAILED"; exit 1; }
    echo "$(date '+%m-%d %H:%M') $v rendered: $(ls $W/renders/visor_targeted/$v/images | wc -l) images"
  fi
done

# training sets: real pool + renders without a visible chin
for v in far edge; do
  S=$T/person_${v}_k8684
  [ -f "$S/info.json" ] && continue
  ~/lowview-synth/.venv/bin/python - "$D/person_real" "$W/renders/visor_targeted/$v" "$S" <<'PYEOF'
import json, os, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from head_in_view import heads_in_view
real, src, out = map(Path, sys.argv[1:])
for sub in ("images", "labels", "meta"):
    (out / sub).mkdir(parents=True, exist_ok=True)
def put(img, lab, meta, name):
    dst = out / "images" / f"{name}.jpg"
    if not dst.exists():
        os.link(img, dst)
    (out / "labels" / f"{name}.txt").write_text(Path(lab).read_text())
    (out / "meta" / f"{name}.json").write_text(Path(meta).read_text())
stems = [Path(l.strip()).stem for l in open(real / "pool.txt") if l.strip()]
for s in stems:
    put(real / "images" / f"{s}.jpg", real / "labels" / f"{s}.txt", real / "meta" / f"{s}.json", s)
kept = dropped = 0
for m in sorted((src / "meta").glob("*.json")):
    meta = json.load(open(m)); v = meta["effects"]["visor"]
    if any(c >= v["first_visible_row"] for _, c, _ in heads_in_view(meta, 640, 480)):
        dropped += 1; continue
    put(src / "images" / f"{m.stem}.jpg", src / "labels_person" / f"{m.stem}.txt", m, f"r_{m.stem}"); kept += 1
(out / "info.json").write_text(json.dumps({"real": len(stems), "renders": kept, "dropped_chin_visible": dropped}))
print(out.name, "real", len(stems), "renders", kept, "dropped (chin visible)", dropped)
PYEOF
done

train() {   # run name, set dir, seed
  local f=$W/models/runs/$1/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && return
  echo "$(date '+%m-%d %H:%M') start $1"
  $PY train/train_yolo.py --data "$2" --name "$1" --seed "$3" --epochs 50 --val-list "$VAL" --val-fraction 0 \
    --cache ram --device 0 > "$LOG/$1.log" 2>&1 && echo "$(date '+%m-%d %H:%M') ok $1" || echo "$(date '+%m-%d %H:%M') FAILED $1"
}
evaluate() {
  $PY eval/person_eval.py --real "$D/person_real" --runs $W/models/runs/v2person_{far,edge}_k8684_yolo26n_s* \
    --out "$W/logs/v2_person/results.csv" > "$LOG/eval.log" 2>&1
  $PY eval/recall_ops.py "$D/person_real" "$LOG/recall_ops.csv" $W/models/runs/v2person_{far,edge}_k8684_yolo26n_s* \
    > "$LOG/recall_ops.log" 2>&1
  echo "$(date '+%m-%d %H:%M') eval done ($1)"
}
for s in 0 1 2; do
  for v in far edge; do train v2person_${v}_k8684_yolo26n_s$s "$T/person_${v}_k8684" $s; done
  [ $s -eq 0 ] && evaluate "seed 0"
done
evaluate "all seeds"
echo "all done $(date)"
