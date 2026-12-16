"""Does darkness or blur cost recall? Per ground-truth lower-body box: found or not (best IoU with a prediction
above conf), mean brightness of the box, and sharpness = variance of the Laplacian of the box, both on the
grey image. Recall per quintile of brightness and of sharpness, and per location.
Use frames the model never trained on (e.g. pool lines k: for a run trained on the first k pool frames)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from ultralytics import YOLO

weights, lst, start, conf = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
imgs = [l.strip() for l in open(lst) if l.strip()][start:]
model = YOLO(weights)
LAP = ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)

def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)

rows = []
for i in range(0, len(imgs), 64):
    batch = imgs[i:i + 64]
    for path, r in zip(batch, model.predict(batch, imgsz=640, conf=conf, verbose=False, device=0)):
        lab = Path(path.replace("/images/", "/labels/")).with_suffix(".txt")
        g = np.array([[float(v) for v in l.split()[1:]] for l in open(lab) if l.strip()]).reshape(-1, 4)
        if not len(g):
            continue
        loc = json.load(open(Path(path.replace("/images/", "/meta/")).with_suffix(".json")))["location"]
        H, W = r.orig_shape
        gx = np.c_[(g[:, 0] - g[:, 2] / 2) * W, (g[:, 1] - g[:, 3] / 2) * H, (g[:, 0] + g[:, 2] / 2) * W, (g[:, 1] + g[:, 3] / 2) * H]
        p = r.boxes.xyxy.cpu().numpy()
        best = iou(gx, p).max(1) if len(p) else np.zeros(len(gx))
        im = Image.open(path).convert("L")
        lap = np.asarray(im.filter(LAP), dtype=np.float32) - 128
        a = np.asarray(im, dtype=np.float32)
        for j in range(len(gx)):
            x1, y1, x2, y2 = [int(round(v)) for v in gx[j]]
            x1, y1 = max(x1, 0), max(y1, 0); x2, y2 = max(x2, x1 + 2), max(y2, y1 + 2)
            rows.append((best[j] >= 0.5, best[j] >= 0.3, float(a[y1:y2, x1:x2].mean()),
                         float(lap[y1:y2, x1:x2].var()), g[j, 3], loc))

hit = np.array([r[0] for r in rows]); hit3 = np.array([r[1] for r in rows])
br = np.array([r[2] for r in rows]); sh = np.array([r[3] for r in rows]); h = np.array([r[4] for r in rows])
print(f"boxes {len(rows)}  recall@0.5 {hit.mean():.3f}  recall@0.3 {hit3.mean():.3f}  (conf {conf})")
for name, v in (("brightness", br), ("sharpness (Laplacian var)", sh)):
    q = np.quantile(v, [0.2, 0.4, 0.6, 0.8])
    b = np.digitize(v, q)
    print(name, "quintile edges", np.round(q, 1))
    for k in range(5):
        m = b == k
        print(f"   q{k + 1}: n {m.sum():5d}  recall@0.5 {hit[m].mean():.3f}  recall@0.3 {hit3[m].mean():.3f}  median box h {np.median(h[m]):.2f}")
# sharpness depends on box size and brightness; compare within mid-size, mid-brightness boxes
m = (h > 0.15) & (h < 0.4) & (br > 60) & (br < 160)
q = np.quantile(sh[m], [0.2, 0.4, 0.6, 0.8]); b = np.digitize(sh[m], q)
print("sharpness, only boxes h 0.15-0.40 and brightness 60-160:", m.sum())
for k in range(5):
    print(f"   q{k + 1}: recall@0.5 {hit[m][b == k].mean():.3f}")
by = defaultdict(list)
for r in rows:
    by[r[5]].append(r)
print("per location: n, recall@0.5, median brightness, median sharpness")
for loc, rs in sorted(by.items()):
    print(f"   {loc:22s} {len(rs):5d} {np.mean([r[0] for r in rs]):.3f} {np.median([r[2] for r in rs]):6.1f} {np.median([r[3] for r in rs]):7.1f}")
