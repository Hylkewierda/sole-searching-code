"""Audit rendered re-identification passages (generator/scene_pairs.py). Per site two contact sheets:

  site_<i>_frames.jpg  one row per identity: passage 0 at camera A and at camera B, three frames each, with
                       the shoe boxes (green), crop C (blue) and crop D (orange)
  site_<i>_crops.jpg   one row per identity: crop A of the largest shoe and crop D, at camera A and camera B,
                       so you can judge by eye whether the same identity looks alike across the two cameras

Row labels give the shoe model and the person; identities that share a shoe or a person are marked.
Checks by eye: the walker is in view in every frame, feet on the floor, the same trousers and shoes at both
cameras, crop D reaches just over the trouser hem.

    python scripts/audit_pairs.py <renders>/reid_v1_train --out <dir> [--sites 0-1]
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reid.crops import crop_boxes  # noqa: E402

THUMB = (240, 180)
CROP = 128


def label(meta, ident):
    r = meta["identities"][ident]
    s = f"id{ident} {r['model'][:18]}" + (f" colour {r['variant']}" if r.get("variant") else "") + f" person {r['person']}"
    if r["shared_shoe_with"] is not None:
        s += f" | shoe of id{r['shared_shoe_with']}"
    if r["shared_person_with"] is not None:
        s += f" | person of id{r['shared_person_with']}"
    if r.get("shared_shape_with") is not None:
        s += f" | model of id{r['shared_shape_with']}, other colour"
    if r.get("twin_of") is not None:
        s += f" | shoe + {r['twin_keeps']} of id{r['twin_of']}"
    return s


def fit(img, size):
    im = img.copy()
    im.thumbnail(size)
    canvas = Image.new("RGB", size, (40, 40, 40))
    canvas.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sites", default=None, help="range like 0-3; default all finished sites")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sites = sorted(p for p in args.renders.glob("site_*") if (p / "site.json").exists())
    if args.sites:
        lo, hi = (int(v) for v in args.sites.split("-"))
        sites = [p for p in sites if lo <= int(p.name.split("_")[1]) <= hi]
    for sd in sites:
        meta = json.loads((sd / "site.json").read_text())
        rows = [json.loads(line) for line in (sd / "frames.jsonl").read_text().splitlines()]
        by = {}
        for r in rows:
            by.setdefault((r["identity"], r["camera"], r["passage"]), []).append(r)
        n_id = len(meta["identities"])
        pad_l = 300
        sheet = Image.new("RGB", (pad_l + 6 * THUMB[0], n_id * THUMB[1]), (20, 20, 20))
        crops = Image.new("RGB", (pad_l + 4 * CROP, n_id * CROP), (20, 20, 20))
        d1, d2 = ImageDraw.Draw(sheet), ImageDraw.Draw(crops)
        for i in range(n_id):
            d1.text((6, i * THUMB[1] + 6), label(meta, i), fill=(255, 255, 255))
            d2.text((6, i * CROP + 6), label(meta, i), fill=(255, 255, 255))
            for ci, cam in enumerate(("A", "B")):
                frames = by.get((i, cam, 0), [])
                picks = [frames[j] for j in (0, len(frames) // 2, len(frames) - 1)] if frames else []
                for j, r in enumerate(picks):
                    img = Image.open(sd / "images" / f"{r['image']}.jpg").convert("RGB")
                    draw = ImageDraw.Draw(img)
                    boxes = [s["box_px"] for s in r["shoes"] if s["labeled"]]
                    for b in boxes:
                        draw.rectangle(b, outline=(0, 230, 0), width=2)
                    cb = crop_boxes(boxes, img.width, img.height)
                    if cb["C"]:
                        draw.rectangle(cb["C"], outline=(0, 120, 255), width=1)
                        draw.rectangle(cb["D"], outline=(255, 140, 0), width=2)
                    sheet.paste(fit(img, THUMB), (pad_l + (3 * ci + j) * THUMB[0], i * THUMB[1]))
                # crops from the middle frame with the largest visible shoe
                best = max((r for f in by.values() for r in f if r["identity"] == i and r["camera"] == cam),
                           key=lambda r: max([s["visible_px"] for s in r["shoes"] if s["labeled"]], default=0),
                           default=None)
                if best is None:
                    continue
                img = Image.open(sd / "images" / f"{best['image']}.jpg").convert("RGB")
                shoes = [s for s in best["shoes"] if s["labeled"]]
                if not shoes:
                    continue
                cb = crop_boxes([s["box_px"] for s in shoes], img.width, img.height)
                a = cb["A"][max(range(len(shoes)), key=lambda k: shoes[k]["visible_px"])]
                crops.paste(fit(img.crop(a), (CROP, CROP)), (pad_l + 2 * ci * CROP, i * CROP))
                crops.paste(fit(img.crop(cb["D"]), (CROP, CROP)), (pad_l + (2 * ci + 1) * CROP, i * CROP))
        d1.text((pad_l + 6, 2), "camera A, passage 0", fill=(255, 255, 0))
        d1.text((pad_l + 3 * THUMB[0] + 6, 2), "camera B, passage 0", fill=(255, 255, 0))
        d2.text((pad_l + 2, 2), "A: crop A | crop D", fill=(255, 255, 0))
        d2.text((pad_l + 2 * CROP + 2, 2), "B: crop A | crop D", fill=(255, 255, 0))
        sheet.save(args.out / f"{sd.name}_frames.jpg", quality=88)
        crops.save(args.out / f"{sd.name}_crops.jpg", quality=92)
        print(f"{sd.name}: {n_id} identities, {len(rows)} images -> {args.out}")


if __name__ == "__main__":
    main()
