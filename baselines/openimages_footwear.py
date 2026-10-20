"""Baseline: YOLO26n fine-tuned on Open Images footwear (eye-level photos).

Answers "how far do you get with the largest existing shoe dataset?" before any
low-viewpoint or synthetic data is involved.

Steps:
  prepare  download footwear images via the FiftyOne zoo, map all footwear classes
           to a single class "shoe", drop images with group-of boxes, export YOLO format
  train    fine-tune a COCO-pretrained YOLO on the exported dataset

Example (Colab):
  python openimages_footwear.py prepare --out /content/oi_footwear --max-train 20000
  python openimages_footwear.py train --data /content/oi_footwear/dataset.yaml \
      --project /content/drive/MyDrive/lowview-synth/runs --name oi_footwear_yolo26n_s0
"""

import argparse
import json
from pathlib import Path

# Open Images annotates the most specific class only, so a boot has a "Boot" box and
# no "Footwear" box. Roller skates are left out on purpose.
OI_CLASSES = ["Footwear", "Boot", "High heels", "Sandal"]
CLASS_NAME = "shoe"


def prepare(args):
    import fiftyone as fo
    import fiftyone.zoo as foz
    from fiftyone import ViewField as F

    fo.config.dataset_zoo_dir = str(args.cache)
    splits = {"train": (args.train_split, args.max_train), "val": ("validation", args.max_val)}
    stats = {}
    for yolo_split, (oi_split, max_samples) in splits.items():
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split=oi_split,
            label_types=["detections"],
            classes=OI_CLASSES,
            max_samples=max_samples,
            shuffle=True,
            seed=args.seed,
            dataset_name=f"oi-footwear-{oi_split}-{max_samples}-{args.seed}",
        )
        view = ds.filter_labels("ground_truth", F("label").is_in(OI_CLASSES), only_matches=True)
        # A group-of box covers several shoes at once (a shoe rack, a crowd); the shoes
        # inside are not boxed individually, so these images would teach wrong negatives.
        n_before = len(view)
        view = view.match(
            F("ground_truth.detections").filter(F("IsGroupOf") == True).length() == 0  # noqa: E712
        )
        view = view.map_labels("ground_truth", {c: CLASS_NAME for c in OI_CLASSES})
        view.export(
            export_dir=str(args.out),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="ground_truth",
            split=yolo_split,
            classes=[CLASS_NAME],
        )
        stats[yolo_split] = {
            "oi_split": oi_split,
            "images_loaded": n_before,
            "images_exported": len(view),
            "boxes": view.count("ground_truth.detections"),
        }
        print(yolo_split, stats[yolo_split])

    (args.out / "prepare.json").write_text(json.dumps({
        "oi_classes": OI_CLASSES, "class_name": CLASS_NAME, "seed": args.seed,
        "max_train": args.max_train, "max_val": args.max_val, "splits": stats,
    }, indent=1))
    print(f"dataset written to {args.out}/dataset.yaml")


def train(args):
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        project=str(args.project),
        name=args.name,
        exist_ok=False,
        device=args.device,
        workers=args.workers,
        fraction=args.fraction,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True, type=Path, help="YOLO export directory")
    p.add_argument("--cache", type=Path, default=Path("oi_cache"), help="FiftyOne download directory")
    p.add_argument("--max-train", type=int, default=20000)
    p.add_argument("--max-val", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-split", default="train",
                   help="Open Images split used as train; 'validation' for a quick local smoke test")
    p.set_defaults(func=prepare)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True, type=Path, help="dataset.yaml from prepare")
    t.add_argument("--model", default="yolo26n.pt", help="COCO-pretrained weights")
    t.add_argument("--project", required=True, type=Path, help="where runs are saved")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=-1, help="-1 = auto-fit GPU memory")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None, help="e.g. 0, mps or cpu; default lets Ultralytics choose")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--fraction", type=float, default=1.0, help="train on a fraction (smoke tests)")
    t.set_defaults(func=train)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
