"""Does a pose model see anything on the real low cameras? Runs it on the labelled test frames and reports, per set,
how many frames with shoes get a person, how many shoe boxes an ankle reaches, and, on frames with two or more shoes,
how many shoes end up in a pair. There is no owner per shoe in the labels, so this measures coverage, not correctness.
Real frames stay local; only numbers and keypoints are written.

    python -m scripts.pose_real --set cam1=<export.json> --set cam2=<export.json> --doc-root <dir> --weights <pose.pt> --out <file.json>
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

from ultralytics import YOLO

from reid.clips import ANKLES, KP_CONF, POSE_REACH, ankle_distance, pose_group
from scripts.pose_walk import people

PERSON_CONF = 0.25


def shoe_boxes(task):
    out = []
    for r in (task.get("annotations") or [{}])[0].get("result", []):
        v = r.get("value", {})
        if "shoe" in v.get("rectanglelabels", []):
            w, h = r["original_width"], r["original_height"]
            x, y = v["x"] * w / 100, v["y"] * h / 100
            out.append([x, y, x + v["width"] * w / 100, y + v["height"] * h / 100, 1.0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="name=Label Studio export")
    ap.add_argument("--doc-root", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    model = YOLO(args.weights)
    keep = {}
    for spec in args.set:
        name, export = spec.split("=", 1)
        c, rows = Counter(), []
        for task in json.loads(Path(export).read_text()):
            shoes = shoe_boxes(task)
            if not shoes:
                continue
            path = args.doc_root / unquote(task["data"]["image"].split("?d=", 1)[1])
            found = people(model.predict(str(path), conf=args.conf, verbose=False)[0])
            kept = [p for p in found if p["conf"] >= PERSON_CONF]
            groups = pose_group(shoes, [p["kp"] for p in kept])
            ankles = [p["kp"][a][:2] for p in kept for a in ANKLES if p["kp"][a][2] >= KP_CONF]
            c["frames with shoes"] += 1
            c["shoes"] += len(shoes)
            c["frames with a person"] += bool(kept)
            c["frames with an ankle"] += bool(ankles)
            c["shoes near an ankle"] += sum(any(ankle_distance(s, *k) <= POSE_REACH for k in ankles) for s in shoes)
            if len(shoes) >= 2:
                c["frames with 2+ shoes"] += 1
                c["frames with 2+ shoes and a pair"] += any(len(g) == 2 for g in groups)
                c["shoes in frames with 2+ shoes"] += len(shoes)
                c["of those in a pair"] += sum(len(g) for g in groups if len(g) == 2)
            if len(shoes) >= 3:
                c["frames with 3+ shoes"] += 1
                c["frames with 3+ shoes and 2+ people"] += len(kept) >= 2
            rows.append({"image": str(path), "shoes": shoes, "people": kept})
        keep[name] = {"counts": c, "frames": rows}
        print(name, dict(c), flush=True)
    args.out.write_text(json.dumps(keep))


if __name__ == "__main__":
    main()
