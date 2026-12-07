"""Run a pose model over every frame of the walking sequences (generator/scene_walk.py), as input for
reid/check_pairing.py --poses. One JSON file per model and sequence: per frame the people found, each with
box, confidence and the 17 COCO keypoints [x, y, conf].

    python scripts/pose_walk.py <renders>/walk_v1 --out <dir> --model yolov8m-pose=<weights> [--model ...]
"""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def people(result):
    if result.keypoints is None or result.boxes is None:
        return []
    kp = result.keypoints.data.tolist()
    return [{"box": [round(v, 1) for v in b], "conf": round(c, 3), "kp": [[round(v, 3) for v in p] for p in k]}
            for b, c, k in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), kp)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=weights")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    seqs = sorted(s for s in Path(args.renders).glob("seq_*") if (s / "meta" / "sequence.json").exists())
    for spec in args.model:
        name, weights = spec.split("=", 1)
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        model = YOLO(weights)
        for sd in seqs:
            images = sorted(str(p) for p in (sd / "images").glob("*.jpg"))
            frames = []
            for i in range(0, len(images), args.batch):
                results = model.predict(images[i:i + args.batch], conf=args.conf, imgsz=args.imgsz, verbose=False)
                frames += [people(r) for r in results]
            (out / f"{sd.name}.json").write_text(json.dumps(frames))
            print(name, sd.name, sum(map(bool, frames)), "of", len(frames), "frames with a person", flush=True)


if __name__ == "__main__":
    main()
