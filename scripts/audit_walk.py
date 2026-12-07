"""Audit walking sequences (generator/scene_walk.py): an animated GIF per sequence with the shoe boxes
(colour = track id), the walker boxes (thin white) and the frame number, plus a contact sheet of
every 5th frame. Checks by eye: feet stay on the floor while planted, the swing foot moves forward,
ids do not jump between shoes, boxes follow the smeared shoe.

    python scripts/audit_walk.py <renders>/walk_v1 --out <dir> [--seqs 0-9]
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230)]


def read_gt(path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            f, tid, x, y, w, h = (float(v) for v in line.split(",")[:6])
            rows.setdefault(int(f) - 1, []).append((int(tid), x, y, w, h))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", help="range a-b of sequence indices")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs = sorted(Path(args.renders).glob("seq_*"))
    if args.seqs:
        a, b = (int(v) for v in args.seqs.split("-"))
        seqs = [s for s in seqs if a <= int(s.name[4:]) <= b]
    for sd in seqs:
        if not (sd / "meta" / "sequence.json").exists():
            continue
        gt, pairs = read_gt(sd / "gt" / "gt.txt"), read_gt(sd / "gt" / "gt_pair.txt")
        frames = []
        for img_path in sorted((sd / "images").glob("*.jpg")):
            f = int(img_path.stem)
            im = Image.open(img_path).convert("RGB")
            d = ImageDraw.Draw(im)
            for tid, x, y, w, h in pairs.get(f, []):
                d.rectangle([x - 3, y - 3, x + w + 3, y + h + 3], outline=(255, 255, 255), width=1)
            for tid, x, y, w, h in gt.get(f, []):
                c = COLORS[tid % len(COLORS)]
                d.rectangle([x, y, x + w, y + h], outline=c, width=2)
                d.text((x + 2, y - 11), str(tid), fill=c)
            d.text((5, 5), f"{sd.name} f{f}", fill=(255, 255, 0))
            frames.append(im)
        if not frames:
            continue
        fps = 10
        frames[0].save(out / f"{sd.name}.gif", save_all=True, append_images=frames[1:],
                       duration=int(1000 / fps), loop=0)
        sheet_frames = frames[::5][:12]
        tw, th = 320, 240
        cols = 4
        sheet = Image.new("RGB", (tw * cols, th * ((len(sheet_frames) + cols - 1) // cols)))
        for i, fr in enumerate(sheet_frames):
            sheet.paste(fr.resize((tw, th)), ((i % cols) * tw, (i // cols) * th))
        sheet.save(out / f"{sd.name}_sheet.jpg", quality=85)
        print(sd.name, len(frames), "frames")


if __name__ == "__main__":
    main()
