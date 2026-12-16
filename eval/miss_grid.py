"""Grid of real lower-body boxes a model misses (best IoU < 0.3 at conf), on frames it never trained on.
Each tile: the box with context, ground truth red, nearest prediction green. Local viewing only (real frames)."""
import random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

weights, lst, start, conf, out = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
imgs = [l.strip() for l in open(lst) if l.strip()][start:]
model = YOLO(weights)
def iou(a, b):
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1]); x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)
miss = []; n = 0
for i in range(0, len(imgs), 64):
    batch = imgs[i:i + 64]
    for path, r in zip(batch, model.predict(batch, imgsz=640, conf=conf, verbose=False, device=0)):
        lab = Path(path.replace("/images/", "/labels/")).with_suffix(".txt")
        g = [list(map(float, l.split()[1:])) for l in open(lab) if l.strip()]
        H, W = r.orig_shape; p = r.boxes.xyxy.cpu().numpy()
        for cx, cy, w, h in g:
            n += 1
            gb = np.array([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
            ious = iou(gb, p) if len(p) else np.zeros(0)
            if not len(ious) or ious.max() < 0.3:
                miss.append((path, gb, p[ious.argmax()] if len(ious) else None, h))
print(f"{len(miss)} missed of {n} boxes")
random.Random(0).shuffle(miss)
T = 200; cols = 8; rows = 6
grid = Image.new("RGB", (cols * T, rows * T), (40, 40, 40))
for k, (path, gb, pb, h) in enumerate(miss[:cols * rows]):
    im = Image.open(path).convert("RGB"); d = ImageDraw.Draw(im)
    d.rectangle(list(gb), outline=(255, 40, 40), width=3)
    if pb is not None:
        d.rectangle(list(pb), outline=(40, 255, 40), width=2)
    cx, cy = (gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2
    s = max(gb[2] - gb[0], gb[3] - gb[1]) * 1.8 + 60
    tile = im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((T - 4, T - 4))
    grid.paste(tile, ((k % cols) * T + 2, (k // cols) * T + 2))
grid.save(out, quality=85)
hs = np.array([m[3] for m in miss]); print("missed box h: median %.3f, share < 0.1: %.2f" % (np.median(hs), np.mean(hs < 0.1)))
