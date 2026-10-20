"""Validate YOLO/metadata agreement and draw review overlays (not dataset labels)."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def review(root):
    root = Path(root)
    dest = root / "review"
    dest.mkdir(exist_ok=True)
    tiles = []
    boxes = 0
    for path in sorted((root / "images").glob("*.jpg")):
        im = Image.open(path).convert("RGB")
        w, h = im.size
        meta = json.loads((root / "meta" / f"{path.stem}.json").read_text())
        rows = (root / "labels" / f"{path.stem}.txt").read_text().splitlines()
        labeled = [s for s in meta["shoes"] if s["labeled"]]
        assert len(rows) == len(labeled), path
        draw = ImageDraw.Draw(im)
        for row, shoe in zip(rows, labeled):
            cls, x, y, bw, bh = map(float, row.split())
            assert cls == 0 and 0 < bw <= 1 and 0 < bh <= 1
            box = ((x - bw / 2) * w, (y - bh / 2) * h,
                   (x + bw / 2) * w, (y + bh / 2) * h)
            assert all(abs(a - b) < 0.001 for a, b in zip(box, shoe["box_px"]))
            assert 0 <= shoe["box_px"][0] < shoe["box_px"][2] <= w
            assert 0 <= shoe["box_px"][1] < shoe["box_px"][3] <= h
            draw.rectangle(box, outline=(40, 255, 90), width=2)
            draw.text((box[0] + 2, max(24, box[1] - 13)), shoe["name"], fill=(40, 255, 90))
            boxes += 1
        draw.rectangle((0, 0, w, 22), fill=(20, 20, 20))
        draw.text((6, 5), f"{root.name} / {path.stem} | {meta['people']} people | h={meta['camera']['height_m']}m", fill="white")
        im.save(dest / f"{path.stem}.png")
        tiles.append(im.resize((480, 360)))
    sheet = Image.new("RGB", (960, ((len(tiles) + 1) // 2) * 360), (24, 24, 24))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 2) * 480, (i // 2) * 360))
    sheet.save(dest / "contact_sheet.jpg", quality=92)
    result = {"images": len(tiles), "boxes": boxes, "metadata_yolo_agree": True}
    (dest / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(root, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    for root in parser.parse_args().roots:
        review(root)
