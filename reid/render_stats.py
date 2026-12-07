"""Calibration of E5a: do the rendered camera roles show the same two ratios
as the real entrance and exit cameras?

Two numbers per camera (role), measured the same way on renders and on real frames:
  height     median shoe box height in pixels, scaled to an image height of 480
  sharpness  median sharpness of the single-shoe crops (crop A): grey, 64 x 64, variance of the edge image
Ratios near / walk_by (renders) against exit / entrance (real). Objective: sum of squared log2 differences of the two
ratios; the grid point with the smallest wins, a tie goes to the one closest to v1 (the plan).

    python -m reid.render_stats --real <store run of 3-5 Nov> > real.json            # on the Mac: real medians only
    python -m reid.render_stats --target real.json <renders>/reid_v3_calib_D1S1E1 ...  # where the renders are

Only the two real medians per camera leave the Mac (real.json), no image, crop, pair or label.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from reid.crops import crop_boxes

SIDE = 64


def sharpness(img):
    g = img.convert("L").resize((SIDE, SIDE))
    return float(np.asarray(g.filter(ImageFilter.FIND_EDGES), dtype=float)[2:-2, 2:-2].var())


def real_stats(run):
    """Exit and entrance medians of a store run: detector boxes for height, stored A crops for sharpness."""
    passages = json.loads((run / "passages.json").read_text())
    out = {}
    for cam, name in (("out", "exit"), ("in", "entrance")):
        det = json.loads((run / "detections" / f"{cam}.json").read_text())
        h = [b[3] - b[1] for bs in det.values() for b in bs]
        s = [sharpness(Image.open(run / "crops" / rel)) for p in passages if p["camera"] == cam
             for rel in p["crops"].get("A", [])]
        out[name] = {"height": float(np.median(h)), "sharpness": float(np.median(s)), "boxes": len(h), "crops": len(s)}
    out["ratio_height"] = out["exit"]["height"] / out["entrance"]["height"]
    out["ratio_sharpness"] = out["exit"]["sharpness"] / out["entrance"]["sharpness"]
    return out


def render_stats(root):
    """near and walk_by medians of rendered sites (frames.jsonl with a role per frame)."""
    vals = {"near": {"height": [], "sharpness": []}, "walk_by": {"height": [], "sharpness": []}}
    sites = sorted(d for d in root.glob("site_*") if (d / "site.json").exists())
    for sd in sites:
        for line in (sd / "frames.jsonl").read_text().splitlines():
            r = json.loads(line)
            boxes = [s["box_px"] for s in r["shoes"] if s.get("labeled")]
            if not boxes or not r.get("role"):
                continue
            img = Image.open(sd / "images" / f"{r['image']}.jpg").convert("RGB")
            scale = 480 / img.size[1]
            for b, a in zip(boxes, crop_boxes(boxes, *img.size)["A"]):
                if a[2] - a[0] >= 4 and a[3] - a[1] >= 4:
                    vals[r["role"]]["height"].append((b[3] - b[1]) * scale)
                    vals[r["role"]]["sharpness"].append(sharpness(img.crop(a)))
    out = {"sites": len(sites)}
    for role, v in vals.items():
        out[role] = {"height": float(np.median(v["height"])) if v["height"] else None,
                     "sharpness": float(np.median(v["sharpness"])) if v["sharpness"] else None,
                     "crops": len(v["height"])}
    if out["near"]["crops"] and out["walk_by"]["crops"]:
        out["ratio_height"] = out["near"]["height"] / out["walk_by"]["height"]
        out["ratio_sharpness"] = out["near"]["sharpness"] / out["walk_by"]["sharpness"]
    return out


def objective(stats, target):
    return (math.log2(stats["ratio_height"] / target["ratio_height"]) ** 2
            + math.log2(stats["ratio_sharpness"] / target["ratio_sharpness"]) ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("renders", type=Path, nargs="*")
    ap.add_argument("--real", type=Path, help="store run: print the real medians as json and stop")
    ap.add_argument("--target", type=Path, help="json written by --real")
    args = ap.parse_args()
    if args.real:
        print(json.dumps(real_stats(args.real), indent=1))
        return
    target = json.loads(args.target.read_text())
    print(f"target: height ratio {target['ratio_height']:.2f}, sharpness ratio {target['ratio_sharpness']:.2f}")
    print("| renders | sites | near height | walk-by height | height ratio | near sharp | walk-by sharp | "
          "sharpness ratio | objective |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for root in args.renders:
        s = render_stats(root)
        if "ratio_height" not in s:
            print(f"| {root.name} | {s['sites']} | no crops of both roles |")
            continue
        o = objective(s, target)
        rows.append((o, root.name))
        print(f"| {root.name} | {s['sites']} | {s['near']['height']:.0f} | {s['walk_by']['height']:.0f} | "
              f"{s['ratio_height']:.2f} | {s['near']['sharpness']:.0f} | {s['walk_by']['sharpness']:.0f} | "
              f"{s['ratio_sharpness']:.2f} | {o:.3f} |")
    if rows:
        print(f"\nbest: {min(rows)[1]} (objective {min(rows)[0]:.3f})")


if __name__ == "__main__":
    main()
