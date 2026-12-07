"""Run shoe detectors over every frame of the walking sequences (generator/scene_walk.py), as input for
eval/eval_walk_tracking.py. One text file per model and sequence, one row per box:
frame (1-based, as gt.txt), x1, y1, x2, y2, confidence. A low confidence floor is kept so the tracker
can use weak boxes in its second association step.

    python scripts/detect_walk.py <renders>/walk_v1 --out <dir> --model p9_4000_s0=<best.pt> [--model ...]
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=weights")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    seqs = sorted(s for s in Path(args.renders).glob("seq_*") if (s / "meta" / "sequence.json").exists())
    for spec in args.model:
        name, weights = spec.split("=", 1)
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        model = YOLO(weights)
        for sd in seqs:
            dst = out / f"{sd.name}.txt"
            if dst.exists():
                continue
            imgs = sorted((sd / "images").glob("*.jpg"))
            rows = []
            for i in range(0, len(imgs), args.batch):
                chunk = imgs[i:i + args.batch]
                for p, r in zip(chunk, model.predict([str(x) for x in chunk], conf=args.conf, imgsz=args.imgsz,
                                                     device=args.device, verbose=False)):
                    f = int(p.stem) + 1
                    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                        rows.append(f"{f},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},{c:.4f}")
            tmp = dst.with_suffix(".tmp")
            tmp.write_text("".join(x + "\n" for x in rows))
            tmp.rename(dst)
        print(name, len(seqs), "sequences", flush=True)


if __name__ == "__main__":
    main()
