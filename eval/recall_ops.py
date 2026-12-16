"""Recall and precision of the lower-body models at several confidence thresholds (IoU 0.5), from the
Ultralytics PR curves. For choosing an operating point that favours recall: pick on val_select only."""
import csv, sys, tempfile
from pathlib import Path
import numpy as np
from ultralytics import YOLO

real = Path(sys.argv[1]); out = Path(sys.argv[2]); runs = [Path(p) for p in sys.argv[3:]]
CONFS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
PMIN = [0.80, 0.85, 0.90]
px = np.linspace(0, 1, 1000)
with open(out, "w", newline="") as f, tempfile.TemporaryDirectory() as tmp:
    w = csv.writer(f)
    w.writerow(["run", "list", "point", "conf", "P", "R"])
    for run in runs:
        for name in ("val_select", "test_known", "test_new"):
            lst = (real / f"{name}.txt").resolve()
            y = Path(tmp) / "d.yaml"
            y.write_text(f"train: {lst}\nval: {lst}\nnames:\n  0: lower_body\n")
            m = YOLO(str(run / "weights/best.pt")).val(data=str(y), imgsz=640, batch=32, device="0", plots=False,
                                                       verbose=False, project=tmp, name="v", exist_ok=True)
            p, r = m.box.p_curve[0], m.box.r_curve[0]
            f1 = 2 * p * r / (p + r + 1e-9); i = int(f1.argmax())
            w.writerow([run.name, name, "maxF1", round(px[i], 3), round(p[i], 4), round(r[i], 4)])
            for c in CONFS:
                i = int(np.searchsorted(px, c))
                w.writerow([run.name, name, f"conf{c}", c, round(p[i], 4), round(r[i], 4)])
            for pm in PMIN:
                ok = np.where(p >= pm)[0]
                i = int(ok[0]) if len(ok) else 999
                w.writerow([run.name, name, f"P>={pm}", round(px[i], 3), round(p[i], 4), round(r[i], 4)])
            f.flush(); print(run.name, name, flush=True)
