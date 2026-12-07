"""Predict a test set with many YOLO weights, one folder per model, skipping models that already have predictions.

Writes <preds>/<name>/predictions.json + run.json in the format of evaluate.py, so curve_map.py, bootstrap_map.py and
evaluate.py (--pred name=<preds>/<name>/predictions.json) can use them. Restartable: lets a long series (re-run
DV1-3, Nov 2026) be tested while later runs are still training.

Example (from the labeling folder):
  python eval/predict_runs.py --gt data/eval/labels/export_cam2.json --doc-root data \
      --preds data/eval/results_v2_dv1_cam2/preds --weights rq1_500_renders_s0=.../best.pt ...
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--doc-root", type=Path)
    ap.add_argument("--preds", required=True, type=Path)
    ap.add_argument("--weights", nargs="+", required=True, metavar="NAME=best.pt")
    args = ap.parse_args()
    if args.doc_root:
        ev.DOC_ROOT = args.doc_root.resolve()
    images = ev.load_ground_truth(args.gt)
    for spec in args.weights:
        name, wt = spec.split("=", 1)
        out = args.preds / name
        if (out / "predictions.json").exists():
            continue
        if not Path(wt).exists():
            print(f"skip {name}: no {wt}")
            continue
        ev.predict_yolo(Path(wt), images, out)
        print(f"{name}: {len(images)} images")


if __name__ == "__main__":
    main()
