#!/bin/bash
# All real lower-body frames (8684) + the 20,000 varied renders of person_dog_mix_v1 (crowd, dogs and 12
# ablation variants: shoes, floors, lighting, camera poses...), person labels only. One factor against the
# curve runs: 0 / 4000 (crowd) / 20,000 (mix) renders on top of all real frames. Seeds 0-2, same recipe.
set -u
cd "$(dirname "$0")/.." || exit 1
W=$HOME/lowview-work; export WORK_ROOT=$W
PY=./baselines/.venv/bin/python
D=$W/datasets; T=$D/train_sets; LOG=$W/logs/v2_person; MIX=$W/export/person_dog_mix_v1/mix
S=$T/person_mix20k_k8684
while tmux has-session -t recall 2>/dev/null; do sleep 60; done
if [ ! -f "$S/info.json" ]; then
$PY - "$D/person_real" "$MIX" "$S" <<'PYEOF'
import json, os, sys
from pathlib import Path
real, mix, out = map(Path, sys.argv[1:])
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
ids = sorted(p.stem for p in (mix / "images").glob("*.jpg"))
for i in ids:
    put(mix / "images" / f"{i}.jpg", mix / "labels_person" / f"{i}.txt", mix / "meta" / f"{i}.json", f"mix_{i}")
(out / "info.json").write_text(json.dumps({"real": len(stems), "renders": len(ids)}))
print("set:", len(stems), "real +", len(ids), "renders")
PYEOF
fi
VAL=$D/person_real/val_select.txt
for s in 0 1 2; do
  n=v2person_mix20k_k8684_yolo26n_s$s
  f=$W/models/runs/$n/results.csv
  [ -f "$f" ] && [ $(( $(wc -l < "$f") - 1 )) -ge 50 ] && continue
  echo "$(date '+%m-%d %H:%M') start $n"
  $PY train/train_yolo.py --data "$S" --name "$n" --seed $s --epochs 50 --val-list "$VAL" --val-fraction 0 \
    --cache ram --device 0 > "$LOG/$n.log" 2>&1 && echo "$(date '+%m-%d %H:%M') ok $n" || echo "$(date '+%m-%d %H:%M') FAILED $n"
done
$PY eval/person_eval.py --real "$D/person_real" --runs $W/models/runs/v2person_mix20k_k8684_yolo26n_s* \
  --out "$LOG/results.csv" > "$LOG/eval_mix20k.log" 2>&1 && echo "eval ok"
$PY eval/recall_ops.py "$D/person_real" "$LOG/recall_ops_mix20k.csv" $W/models/runs/v2person_mix20k_k8684_yolo26n_s{0,1,2} \
  > "$LOG/recall_ops_mix20k.log" 2>&1 && echo "recall ok"
echo "all done $(date)"
