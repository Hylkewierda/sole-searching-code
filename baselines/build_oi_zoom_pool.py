"""Zoomed-in Open Images footwear pool: the check whether shoe scale alone explains why the Open Images baseline drops
on camera 2b (large shoes are 7% of the Open Images pool and 56% of camera 2b).

Same images and draw order as the plain pool (baselines/build_oi_pool.py), so the N = 500 / 1000 sets hold the same
photos. Per image one 4:3 crop from the full-resolution original: a random shoe is picked and the crop is sized so
that this shoe gets a size drawn from the shoe sizes of the renders training set (sqrt of relative box area, file
--sizes, one value per line). The target therefore comes from the renders, not from any test set. A shoe that is
already larger than its target is left at its size (the crop is then the largest 4:3 window that fits). The crop is
placed at a random position that keeps the picked shoe inside. Other shoes are kept, clipped to the crop, if at least
60% of their box lies inside; shoes cut to less than that are dropped from the labels (as in the YOLO mosaic).

  baselines/.venv/bin/python baselines/build_oi_zoom_pool.py --src $WORK_ROOT/datasets/oi_footwear \
      --sizes $WORK_ROOT/datasets/oi_footwear_zoom/render_sizes.txt --out $WORK_ROOT/datasets/oi_footwear_zoom
"""

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image

SIDE = 640
ASPECT = 4 / 3          # camera frames are 640 x 480
KEEP = 0.6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="plain pool dir (pool/ and raw/)")
    ap.add_argument("--sizes", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sizes = [float(x) for x in args.sizes.read_text().split()]
    raw = args.src / "raw/open-images-v7/validation/data"
    pool = args.out / "pool"
    for sub in ("images", "labels", "meta"):
        (pool / sub).mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "boxes": 0, "dropped_boxes": 0, "already_larger": 0, "zoom": []}
    for meta_f in sorted((args.src / "pool/meta").glob("*.json")):
        name = meta_f.stem
        im = Image.open(raw / f"{name[3:]}.jpg").convert("RGB")
        W, H = im.size
        boxes = []   # absolute x1 y1 x2 y2
        for line in (args.src / "pool/labels" / f"{name}.txt").read_text().split("\n"):
            if line.strip():
                _, cx, cy, w, h = map(float, line.split())
                boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
        x1, y1, x2, y2 = rng.choice(boxes)
        bw, bh = x2 - x1, y2 - y1
        target = rng.choice(sizes)
        # crop area A with sqrt(bw*bh / A) = target, A = cw * ch, cw = ASPECT * ch
        ch = math.sqrt(bw * bh / target ** 2 / ASPECT)
        cw = ASPECT * ch
        fit = min(W / cw, H / ch, 1.0)                     # larger than the image: shrink to the largest window
        if fit < 1.0:
            stats["already_larger"] += 1
        cw, ch = cw * fit, ch * fit
        cw, ch = max(cw, bw), max(ch, bh)                  # never cut the picked shoe
        cw, ch = min(cw, W), min(ch, H)
        lo_x, hi_x = max(0.0, x2 - cw), min(x1, W - cw)
        lo_y, hi_y = max(0.0, y2 - ch), min(y1, H - ch)
        ox = rng.uniform(lo_x, hi_x) if hi_x > lo_x else max(0.0, min(x1, W - cw))
        oy = rng.uniform(lo_y, hi_y) if hi_y > lo_y else max(0.0, min(y1, H - ch))
        crop = im.crop((round(ox), round(oy), round(ox + cw), round(oy + ch)))
        lines = []
        for bx1, by1, bx2, by2 in boxes:
            ix1, iy1 = max(bx1, ox), max(by1, oy)
            ix2, iy2 = min(bx2, ox + cw), min(by2, oy + ch)
            if ix2 <= ix1 or iy2 <= iy1 or (ix2 - ix1) * (iy2 - iy1) < KEEP * (bx2 - bx1) * (by2 - by1):
                stats["dropped_boxes"] += 1
                continue
            lines.append(f"0 {((ix1 + ix2) / 2 - ox) / cw:.6f} {((iy1 + iy2) / 2 - oy) / ch:.6f} "
                         f"{(ix2 - ix1) / cw:.6f} {(iy2 - iy1) / ch:.6f}")
        crop.thumbnail((SIDE, SIDE), Image.LANCZOS) if max(crop.size) > SIDE else None
        crop.save(pool / "images" / f"{name}.jpg", quality=92)
        (pool / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        (pool / "meta" / f"{name}.json").write_text(meta_f.read_text())
        stats["images"] += 1
        stats["boxes"] += len(lines)
        stats["zoom"].append(min(W / cw, H / ch))
    z = sorted(stats.pop("zoom"))
    stats["zoom_median"] = round(z[len(z) // 2], 2)
    stats.update({"source": "zoomed crops of " + str(args.src / "pool"), "sizes": str(args.sizes), "seed": args.seed,
                  "keep": KEEP})
    (args.out / "build.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
