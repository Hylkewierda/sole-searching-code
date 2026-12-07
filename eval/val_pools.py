"""mAP50 of trained models on the real validation pools (OWLv2 pseudo-labels), one number per pool.

Used for choosing between generator pilots without touching any test set (re-run of sub-questions
1-3). A pool is a folder <pool>/<location>/{images,labels};
the labels are OWLv2 boxes at conf 0.205, so these numbers are a selection signal, not a result.

Writes one CSV row per (run, pool): run, pool, n_images, map50, map50_95, precision, recall.

Example (ws6):
  baselines/.venv/bin/python eval/val_pools.py --pools $WORK_ROOT/datasets/pool_v2/cam1_val \
      $WORK_ROOT/datasets/pool_v2/cam2_val --runs $WORK_ROOT/models/runs/pv2_p9_s0 --out val_pools.csv
"""

import argparse
import csv
import tempfile
from pathlib import Path

from ultralytics import YOLO


def pool_yaml(pool: Path, tmp: Path) -> tuple[Path, int]:
    images = sorted(pool.glob("*/images/*.jpg"))
    if not images:
        raise SystemExit(f"no images under {pool}/*/images")
    lst = tmp / f"{pool.name}.txt"
    lst.write_text("\n".join(str(p.resolve()) for p in images) + "\n")
    y = tmp / f"{pool.name}.yaml"
    y.write_text(f"train: {lst}\nval: {lst}\nnames:\n  0: shoe\n")
    return y, len(images)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", nargs="+", required=True, type=Path)
    ap.add_argument("--runs", nargs="+", required=True, type=Path, help="run folders with weights/best.pt")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    done = set()
    if args.out.exists():
        with args.out.open() as f:
            done = {(r["run"], r["pool"]) for r in csv.DictReader(f)}
    new = not args.out.exists()
    with tempfile.TemporaryDirectory() as t, args.out.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "pool", "n_images", "map50", "map50_95", "precision", "recall"])
        yamls = [(p.name, *pool_yaml(p, Path(t))) for p in args.pools]
        for run in args.runs:
            wt = run / "weights" / args.weights
            if not wt.exists():
                print(f"skip {run.name}: no {args.weights}")
                continue
            model = YOLO(str(wt))
            for name, y, n in yamls:
                if (run.name, name) in done:
                    continue
                m = model.val(data=str(y), imgsz=640, batch=16, conf=0.001, iou=0.7, device=args.device,
                              plots=False, verbose=False, project=t, name="val")
                w.writerow([run.name, name, n, f"{m.box.map50:.4f}", f"{m.box.map:.4f}",
                            f"{m.box.mp:.4f}", f"{m.box.mr:.4f}"])
                f.flush()
                print(f"{run.name} {name}: mAP50 {m.box.map50:.3f}")


if __name__ == "__main__":
    main()
