"""Train YOLO on a generator output folder (images/ labels/ meta/).

By default the validation split is synthetic and only used to watch training; the model
that is evaluated is then the last epoch (last.pt), never one picked on synthetic validation
data. With --val-list the validation images are real frames of the target camera (unlabeled
by hand, pseudo-labeled by OWLv2, disjoint from every test set) and best.pt, the epoch that
does best on them, is the model to evaluate: training longer on synthetic data alone was
found to hurt real performance (2026-10-08). Splits are made per scene, so the camera poses
of one scene stay together.

The optimizer is fixed instead of Ultralytics' optimizer=auto, which picks AdamW (lr 0.002)
below 10k iterations and MuSGD (lr 0.01) above, so conditions of different sizes could
otherwise train with different optimizers. The defaults equal what auto chose for the pilots.

best.pt is the epoch with the highest mAP50 on the validation images (--select-metric), the metric
that is reported. Ultralytics itself picks on mAP50-95; runs before 2026-10-19 were chosen that way.

Example (local pilot on Apple Silicon):
  baselines/.venv/bin/python train/train_yolo.py --data output/v1_pilot500 \
      --name v1_pilot500_yolo26n_s0 --epochs 50 --device mps
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths   # runs go to DATA_ROOT/models/runs, training data is read from DATA_ROOT/renders


def make_split(data_dir, val_fraction, seed, split_dir, val_list=None):
    images = sorted((data_dir / "images").glob("*.jpg"))
    scene_of = {}
    for img in images:
        meta = json.loads((data_dir / "meta" / f"{img.stem}.json").read_text())
        scene_of[img] = meta["scene"]
    scenes = sorted(set(scene_of.values()))
    random.Random(seed).shuffle(scenes)
    val_scenes = set(scenes[: max(1, round(len(scenes) * val_fraction))])
    train = [str(p.resolve()) for p in images if scene_of[p] not in val_scenes]
    val = [str(p.resolve()) for p in images if scene_of[p] in val_scenes]
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "train.txt").write_text("\n".join(train) + "\n")
    if val_list:   # validate (and pick best.pt) on real target-camera frames instead of synthetic ones
        val = [l.strip() for l in Path(val_list).read_text().splitlines() if l.strip()]
    (split_dir / "val.txt").write_text("\n".join(val) + "\n")
    yaml_path = split_dir / "data.yaml"
    yaml_path.write_text(f"train: {split_dir.resolve()}/train.txt\nval: {split_dir.resolve()}/val.txt\n"
                         "names:\n  0: shoe\n")
    return yaml_path, len(train), len(val)


SELECT_WEIGHTS = {"map50": [0.0, 0.0, 1.0, 0.0], "map50-95": [0.0, 0.0, 0.0, 1.0]}   # [P, R, mAP50, mAP50-95]


def set_fitness(metric):
    """Make Ultralytics pick best.pt (and stop early) on the given metric instead of its mAP50-95."""
    import numpy as np
    from ultralytics.utils.metrics import Metric
    w = np.array(SELECT_WEIGHTS[metric])
    Metric.fitness = lambda self: float((np.nan_to_num(np.array(self.mean_results())) * w).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="generator output folder")
    ap.add_argument("--name", required=True, help="run name, e.g. v1_pilot500_yolo26n_s0")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--lr0", type=float, default=0.002, help="initial learning rate")
    ap.add_argument("--momentum", type=float, default=0.9, help="AdamW beta1 / SGD momentum")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--device", default=None, help="mps, cpu, 0 (cuda); default lets Ultralytics choose")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-list", type=Path, help="text file with real validation images (YOLO labels next to them); "
                    "best.pt is then chosen on these instead of on synthetic images")
    ap.add_argument("--select-metric", choices=sorted(SELECT_WEIGHTS), default="map50",
                    help="validation metric that picks best.pt")
    ap.add_argument("--cache", default=False, help="'ram' loads the images once (useful when they sit on the network share)")
    ap.add_argument("--save-period", type=int, default=-1, help="also save weights every N epochs (epochN.pt)")
    ap.add_argument("--project", type=Path, default=paths.MODELS / "runs")
    args = ap.parse_args()

    paths.require_data_root()
    # Ultralytics settings and downloads on the share, not in ~/Library; one settings folder per OS,
    # because settings.json holds absolute paths (same choice as env.sh)
    yolo_cfg = "ultralytics-linux" if sys.platform.startswith("linux") else "ultralytics"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(paths.CACHE / yolo_cfg))
    args.data = paths.data_path(args.data, paths.RENDERS)
    from ultralytics import YOLO
    set_fitness(args.select_metric)

    run_dir = args.project / args.name
    yaml_path, n_train, n_val = make_split(args.data.resolve(), args.val_fraction, args.seed, run_dir / "split",
                                           args.val_list)
    print(f"train {n_train} images, val {n_val} images "
          f"({'real, used to pick best.pt' if args.val_list else 'synthetic, monitoring only'})")
    YOLO(args.model).train(
        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=args.seed,
        deterministic=True, device=args.device, workers=args.workers,
        optimizer=args.optimizer, lr0=args.lr0, momentum=args.momentum, warmup_bias_lr=0.0,
        project=str(args.project), name=args.name, exist_ok=True, save_period=args.save_period, cache=args.cache,
    )
    (run_dir / "train_info.json").write_text(json.dumps({
        "data": str(args.data.resolve()), "model": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
        "batch": args.batch, "seed": args.seed,
        "optimizer": args.optimizer, "lr0": args.lr0, "momentum": args.momentum, "warmup_bias_lr": 0.0, "device": args.device, "n_train": n_train, "n_val": n_val,
        "val_list": str(args.val_list) if args.val_list else None, "select_metric": args.select_metric,
        "evaluate_with": "weights/best.pt" if args.val_list else "weights/last.pt",
    }, indent=1))


if __name__ == "__main__":
    main()
