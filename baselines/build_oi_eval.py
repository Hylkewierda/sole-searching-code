"""Build a fixed Open Images footwear evaluation set (eye-level photos) for evaluate.py.

Takes the Open Images v7 *test* split, which no detector in this repo trains or validates
on, samples images with footwear (shuffled, seeded), drops images with group-of boxes
(several shoes under one box) and writes:

  data/<name>/images/*.jpg     the images
  data/<name>/gt.json          ground truth in the Label Studio export format that
                               eval/evaluate.py reads (label "shoe", no attributes)
  data/<name>/build.json       split, seed, counts and image ids, for the journal

Example:
  baselines/.venv/bin/python baselines/build_oi_eval.py --name oi_eval_test300 --n 300
  baselines/.venv/bin/python eval/evaluate.py --gt data/oi_eval_test300/gt.json \
      --out eval/runs/oi_eval_test300 --pred v1_pilot500=train/runs/v1_pilot500_yolo26n_s0/weights/last.pt
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from openimages_footwear import CLASS_NAME, OI_CLASSES

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="oi_eval_test300", help="folder under data/")
    ap.add_argument("--n", type=int, default=300, help="images to keep after the group-of filter")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", type=Path, default=paths.CACHE / "oi_cache", help="FiftyOne download directory")
    args = ap.parse_args()

    import fiftyone as fo
    import fiftyone.zoo as foz
    from fiftyone import ViewField as F

    fo.config.dataset_zoo_dir = str(args.cache)
    # Load a margin above n so the group-of filter still leaves n images.
    ds = foz.load_zoo_dataset(
        "open-images-v7", split=args.split, label_types=["detections"], classes=OI_CLASSES,
        max_samples=int(args.n * 1.15), shuffle=True, seed=args.seed,
        dataset_name=f"oi-footwear-eval-{args.split}-{args.n}-{args.seed}",
    )
    view = ds.filter_labels("ground_truth", F("label").is_in(OI_CLASSES), only_matches=True)
    n_loaded = len(view)
    view = view.match(F("ground_truth.detections").filter(F("IsGroupOf") == True).length() == 0)  # noqa: E712
    view.compute_metadata()
    samples = list(view)[: args.n]
    if len(samples) < args.n:
        raise SystemExit(f"only {len(samples)} images left after filtering, wanted {args.n}")

    out = paths.DATASETS / args.name
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    tasks, n_boxes = [], 0
    for s in samples:
        src = Path(s.filepath)
        shutil.copy2(src, img_dir / src.name)
        w, h = s.metadata.width, s.metadata.height
        result = []
        for i, d in enumerate(s.ground_truth.detections):
            x, y, bw, bh = d.bounding_box   # relative [x, y, w, h]
            result.append({
                "id": f"{src.stem}_{i}", "type": "rectanglelabels", "from_name": "label", "to_name": "image",
                "original_width": w, "original_height": h,
                "value": {"x": x * 100, "y": y * 100, "width": bw * 100, "height": bh * 100,
                          "rectanglelabels": [CLASS_NAME]},
            })
        n_boxes += len(result)
        tasks.append({
            "data": {"image": f"/data/local-files/?d={args.name}/images/{src.name}",
                     "location": "openimages", "date": args.split},
            "annotations": [{"result": result}],
        })
    (out / "gt.json").write_text(json.dumps(tasks))
    (out / "build.json").write_text(json.dumps({
        "source": "open-images-v7", "split": args.split, "seed": args.seed, "oi_classes": OI_CLASSES,
        "images_loaded": n_loaded, "images": len(samples), "boxes": n_boxes,
        "image_ids": [Path(s.filepath).stem for s in samples],
    }, indent=1))
    print(f"{len(samples)} images, {n_boxes} boxes -> {out}")


if __name__ == "__main__":
    main()
