"""What kind of lower-body boxes does a model miss? Per ground-truth box on a list (val_select only for
choices): best IoU with any prediction above conf. Buckets: hit (>=0.5), near (0.3-0.5: found, box differs),
missed (<0.3). Reports recall at IoU 0.5 and 0.3 and the missed boxes by size, image position and darkness."""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO

def iou(a, b):
    x1, y1 = np.maximum(a[:, None, :2], b[None, :, :2]).transpose(2, 0, 1)
    x2, y2 = np.minimum(a[:, None, 2:], b[None, :, 2:]).transpose(2, 0, 1)
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)

model, lst = YOLO(sys.argv[1]), Path(sys.argv[2])
confs = [float(c) for c in sys.argv[3:]] or [0.1, 0.25]
imgs = [l.strip() for l in open(lst) if l.strip()]
rows = []   # (conf, best_iou, h, w, cy, cx, brightness, n_gt_in_image)
for i in range(0, len(imgs), 64):
    batch = imgs[i:i + 64]
    for path, r in zip(batch, model.predict(batch, imgsz=640, conf=min(confs), verbose=False, device=0)):
        lab = Path(path.replace("/images/", "/labels/")).with_suffix(".txt")
        g = np.array([[float(v) for v in l.split()[1:]] for l in open(lab) if l.strip()]).reshape(-1, 4)
        if not len(g):
            continue
        H, W = r.orig_shape
        gx = np.c_[(g[:, 0] - g[:, 2] / 2) * W, (g[:, 1] - g[:, 3] / 2) * H, (g[:, 0] + g[:, 2] / 2) * W, (g[:, 1] + g[:, 3] / 2) * H]
        im = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        for c in confs:
            p = r.boxes.xyxy.cpu().numpy()[r.boxes.conf.cpu().numpy() >= c]
            best = iou(gx, p).max(1) if len(p) else np.zeros(len(gx))
            for j, b in enumerate(best):
                x1, y1, x2, y2 = gx[j].astype(int)
                br = float(im[max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)].mean())
                rows.append((c, b, g[j, 3], g[j, 2], g[j, 1], g[j, 0], br, len(gx)))
a = np.array(rows)
for c in confs:
    s = a[a[:, 0] == c]
    print(f"conf {c}: boxes {len(s)}  recall@0.5 {np.mean(s[:, 1] >= 0.5):.3f}  recall@0.3 {np.mean(s[:, 1] >= 0.3):.3f}"
          f"  near(0.3-0.5) {np.mean((s[:, 1] >= 0.3) & (s[:, 1] < 0.5)):.3f}  missed(<0.3) {np.mean(s[:, 1] < 0.3):.3f}")
    m, h = s[s[:, 1] < 0.3], s[s[:, 1] >= 0.5]
    def share(cond_m, cond_h, name):
        print(f"   {name:28s} missed {cond_m.mean():.2f}  vs hit {cond_h.mean():.2f}")
    share(m[:, 2] < 0.1, h[:, 2] < 0.1, "small (h < 0.10)")
    share(m[:, 3] < 0.05, h[:, 3] < 0.05, "narrow (w < 0.05)")
    share((m[:, 5] < 0.08) | (m[:, 5] > 0.92), (h[:, 5] < 0.08) | (h[:, 5] > 0.92), "at left/right edge")
    share(m[:, 4] < 0.3, h[:, 4] < 0.3, "high in image (cy < 0.3)")
    share(m[:, 6] < 50, h[:, 6] < 50, "dark (mean < 50)")
    share(m[:, 7] >= 4, h[:, 7] >= 4, "busy image (>= 4 people)")
