"""Turn a folder of real images (+ optional OWLv2 predictions) into Label Studio tasks.

Images must live under the Label Studio document root (data/ in this repo) as
  data/real/<location>/<YYYYMMDD>/<any name>.jpg
so location and day travel with every image and splits can be made per location/day.

Example:
  python labeling/make_tasks.py --images data/real \
      --predictions baselines/runs/owlv2/real/predictions.json --out data/tasks/real.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths
DOC_ROOT = paths.DATASETS   # must match LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
DATE_RE = re.compile(r"^\d{8}$")


def parse_location_date(rel: Path):
    """data/real/<location>/<YYYYMMDD>/<file> -> (location, date); None if the layout is wrong."""
    parts = rel.parts
    if len(parts) < 3 or not DATE_RE.match(parts[-2]):
        return None
    return parts[-3], parts[-2]


def prediction_result(pred, min_score):
    w, h = pred["width"], pred["height"]
    result = []
    for d in pred["detections"]:
        if d["score"] < min_score:
            continue
        result.append({
            "from_name": "label", "to_name": "image", "type": "rectanglelabels",
            "original_width": w, "original_height": h, "image_rotation": 0,
            "value": {
                "x": 100 * d["x1"] / w, "y": 100 * d["y1"] / h,
                "width": 100 * (d["x2"] - d["x1"]) / w, "height": 100 * (d["y2"] - d["y1"]) / h,
                "rotation": 0, "rectanglelabels": ["shoe"],
            },
            "score": d["score"],
        })
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="folder under data/, e.g. data/real")
    ap.add_argument("--predictions", type=Path, help="predictions.json from baselines/predict_owlv2.py")
    ap.add_argument("--min-score", type=float, default=0.2, help="pre-annotation score threshold")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--doc-root", type=Path,
                    help="Label Studio document root (default: data/ in this repo)")
    args = ap.parse_args()
    global DOC_ROOT
    if args.doc_root:
        DOC_ROOT = args.doc_root.resolve()

    images_dir = args.images.resolve()
    if not images_dir.is_relative_to(DOC_ROOT):
        sys.exit(f"{images_dir} is not under {DOC_ROOT}; Label Studio can only serve files from there")

    preds = {}
    if args.predictions:
        for p in json.loads(args.predictions.read_text()):
            preds[p["image"]] = p

    tasks, bad = [], []
    for path in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        rel_images = path.relative_to(images_dir)
        loc_date = parse_location_date(path.relative_to(DOC_ROOT))
        if loc_date is None:
            bad.append(str(rel_images))
            continue
        task = {"data": {
            "image": f"/data/local-files/?d={path.relative_to(DOC_ROOT).as_posix()}",
            "location": loc_date[0], "date": loc_date[1],
        }}
        pred = preds.get(str(rel_images))
        if pred is not None:
            task["predictions"] = [{"model_version": "owlv2", "result": prediction_result(pred, args.min_score)}]
        tasks.append(task)

    if bad:
        sys.exit(f"{len(bad)} images not in <location>/<YYYYMMDD>/ folders, e.g. {bad[:3]}")
    if args.predictions and not any("predictions" in t for t in tasks):
        sys.exit("no predictions matched any image; was predict_owlv2.py run on the same --images folder?")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tasks, indent=1))
    n_pred = sum("predictions" in t for t in tasks)
    print(f"wrote {len(tasks)} tasks ({n_pred} with pre-annotations) to {args.out}")


if __name__ == "__main__":
    main()
