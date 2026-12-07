"""Build an Open Images footwear pool for the sub-question 1 baseline "the largest existing (eye-level) shoe dataset",
at the same sizes and with the same recipe as renders, Flying Shoes and real frames (runs/final_rq1.sh).

Source: Open Images v7 *validation* split (the eye-level test set oi_eval_test300 comes from the *test* split, so no
image is shared; validation also avoids the ~2 GB train annotations). Footwear, Boot, High heels and Sandal become one
class "shoe"; images with a group-of footwear box are dropped (shoes inside are not boxed one by one), as in
openimages_footwear.py. Images are resized to at most 640 px on the long side (training is at 640 anyway).

Writes <out>/pool/{images,labels,meta} with the draw order in meta, so train/build_train_set_files.py --pool <out>/pool
--real k gives nested sets (500 in 1000 in 2000), and <out>/build.json. ws6 has no internet: build on the Mac and
copy <out>/pool to ws6.

  baselines/.venv/bin/python baselines/build_oi_pool.py --out $WORK_ROOT/datasets/oi_footwear --n 2000
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image

OI_CLASSES = ["Footwear", "Boot", "High heels", "Sandal"]
SIDE = 640


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache", type=Path, help="FiftyOne download folder (default <out>/raw)")
    ap.add_argument("--n", type=int, default=2000, help="pool size after dropping group-of images")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import fiftyone as fo
    import fiftyone.zoo as foz
    from fiftyone import ViewField as F

    fo.config.dataset_zoo_dir = str(args.cache or args.out / "raw")
    # ask for more than n: group-of images are dropped afterwards
    ds = foz.load_zoo_dataset("open-images-v7", split="validation", label_types=["detections"], classes=OI_CLASSES,
                              max_samples=int(args.n * 1.4), shuffle=True, seed=args.seed,
                              dataset_name=f"oi-footwear-val-pool-{args.seed}", persistent=False)
    samples = []
    n_group = 0
    for s in ds.iter_samples():
        dets = [d for d in (s.ground_truth.detections if s.ground_truth else []) if d.label in OI_CLASSES]
        if not dets:
            continue
        if any(d.IsGroupOf for d in dets):
            n_group += 1
            continue
        samples.append((s.filepath, [d.bounding_box for d in dets]))
    samples.sort()                                   # independent of the zoo's iteration order
    random.Random(args.seed).shuffle(samples)
    if len(samples) < args.n:
        raise SystemExit(f"only {len(samples)} usable images, need {args.n}")
    samples = samples[:args.n]

    pool = args.out / "pool"
    for sub in ("images", "labels", "meta"):
        (pool / sub).mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    for order, (path, boxes) in enumerate(samples):
        name = f"oi_{Path(path).stem}"
        im = Image.open(path).convert("RGB")
        im.thumbnail((SIDE, SIDE))
        im.save(pool / "images" / f"{name}.jpg", quality=92)
        # FiftyOne boxes: [x, y, w, h] relative -> YOLO: class cx cy w h
        lines = [f"0 {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}" for x, y, w, h in boxes]
        (pool / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        (pool / "meta" / f"{name}.json").write_text(json.dumps({"scene": name, "order": order}))
        n_boxes += len(boxes)
    (args.out / "build.json").write_text(json.dumps({
        "source": "Open Images v7 validation", "classes": OI_CLASSES, "seed": args.seed, "images": len(samples),
        "boxes": n_boxes, "dropped_group_of": n_group, "max_side": SIDE}, indent=1))
    print(f"{len(samples)} images, {n_boxes} shoes, {n_group} group-of images dropped -> {pool}")


if __name__ == "__main__":
    main()
