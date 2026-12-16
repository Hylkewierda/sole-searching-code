"""Evaluate lower-body runs (runs/v2_person_curve.sh) on the person test lists: test_known (other days of the
training locations), test_new (two locations never trained on), and val_select for reference.
Writes one CSV row per run and list: P, R, mAP50, mAP50-95 of class 0 at Ultralytics' default settings.

Usage: python eval/person_eval.py --real <datasets>/person_real --runs <run dirs...> --out results.csv
"""
import argparse
import csv
import tempfile
from pathlib import Path

from ultralytics import YOLO

LISTS = ("test_known", "test_new", "val_select")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    done = set()
    if a.out.exists():
        done = {(r["run"], r["list"]) for r in csv.DictReader(open(a.out))}
    new = not a.out.exists()
    with open(a.out, "a", newline="") as f, tempfile.TemporaryDirectory() as tmp:
        w = csv.DictWriter(f, fieldnames=["run", "list", "images", "P", "R", "mAP50", "mAP50-95"])
        if new:
            w.writeheader()
        for run in sorted(a.runs):
            best = run / "weights" / "best.pt"
            if not best.exists():
                print("no best.pt:", run)
                continue
            for name in LISTS:
                if (run.name, name) in done:
                    continue
                y = Path(tmp) / f"{name}.yaml"
                lst = (a.real / f"{name}.txt").resolve()
                y.write_text(f"train: {lst}\nval: {lst}\nnames:\n  0: lower_body\n")
                m = YOLO(str(best)).val(data=str(y), imgsz=640, batch=32, device=a.device, plots=False,
                                        verbose=False, project=tmp, name="v", exist_ok=True)
                p, r, ap50, ap = m.box.class_result(0)
                n = sum(1 for _ in open(a.real / f"{name}.txt"))
                w.writerow({"run": run.name, "list": name, "images": n, "P": round(p, 4), "R": round(r, 4),
                            "mAP50": round(ap50, 4), "mAP50-95": round(ap, 4)})
                f.flush()
                print(run.name, name, round(ap50, 3), flush=True)


if __name__ == "__main__":
    main()
