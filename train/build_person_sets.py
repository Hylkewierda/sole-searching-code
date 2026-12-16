"""Training sets for the lower-body curve (second object class, thesis section 4, plan 3 Dec 2026).

Real frames: hand-labeled lower-body boxes (one box per person: what the camera sees, mostly shoes and lower
trousers) from several low cameras, with a fixed location split: test = two locations never used for
training ("new location"), val = other days of the training locations. The val days are split per location
into two halves in time order (earlier half, later half): val_select (picks best.pt) and test_known
("known location").
Only class 0 (lower body) is kept; dog boxes are dropped, as the thesis recipe is single-class.

Renders: the same 4000 images (scenes 0-1999) of the crowd variant without and with the privacy visor
(configs/ablation/p9_crowd_visor.yaml), so the two render conditions differ in the visor only.

Writes under DATASETS:
  person_real/{images,labels,meta}  symlinked images, class-0 labels, meta {"scene": ...}
  person_real/{pool,val_select,test_known,test_new}.txt   pool = training frames in a fixed mixed order
  person_renders/{crowd,visor}/{images,labels,meta}
  train_sets/person_{real,crowd,visor}_k<k>, person_{crowd,visor}_only   (images/labels/meta, symlinks)

Usage: python train/build_person_sets.py --real <dir with images/ labels/> --split <csv stem,split>
           --manifest <csv stem,location,date> --crowd <render dir> --visor <render dir>
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

KS = [100, 300, 1000, 3000]          # plus the whole pool
N_RENDERS = 4000


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def hardlink(src, dst):
    """Images are hard links, not symlinks: train_yolo.py resolves image paths and Ultralytics looks for the
    label next to the resolved path, which for a symlinked render would be its shoe label."""
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def class0(src):
    return "".join(l for l in Path(src).read_text().splitlines(keepends=True) if l.split()[:1] == ["0"])


def build_real(a, out):
    split = {r["stem"]: r["ties_split"] for r in csv.DictReader(open(a.split))}
    man = {r["stem"]: r for r in csv.DictReader(open(a.manifest))}
    for sub in ("images", "labels", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for i, stem in enumerate(sorted(split)):
        img = Path(a.real) / "images" / f"{stem}.jpg"
        assert img.exists(), img
        hardlink(img.resolve(), out / "images" / f"{stem}.jpg")
        lab = Path(a.real) / "labels" / f"{stem}.txt"
        (out / "labels" / f"{stem}.txt").write_text(class0(lab) if lab.exists() else "")
        (out / "meta" / f"{stem}.json").write_text(json.dumps({"scene": 10_000_000 + i, "location":
                                                              man[stem]["location"], "date": man[stem]["date"]}))
        groups[split[stem]].append(stem)
    val_sel, test_known = [], []
    by_loc = defaultdict(lambda: defaultdict(list))
    for stem in groups["val"]:
        by_loc[man[stem]["location"]][man[stem]["date"]].append(stem)
    for loc in sorted(by_loc):   # per location in time order: earlier half -> val_select, later half -> test_known
        stems = sorted((st for day in by_loc[loc] for st in by_loc[loc][day]),
                       key=lambda st: (man[st]["date"], st.split(man[st]["date"])[1][1:7]))
        half = len(stems) // 2
        val_sel.extend(stems[:half]); test_known.extend(stems[half:])
    pool = sorted(groups["train"])
    random.Random(0).shuffle(pool)       # fixed mixed order over the locations; the first k are nested
    lists = {"pool": pool, "val_select": sorted(val_sel), "test_known": sorted(test_known),
             "test_new": sorted(groups["test"])}
    for name, stems in lists.items():
        (out / f"{name}.txt").write_text("".join(f"{(out / 'images').resolve()}/{s}.jpg\n" for s in stems))
    info = {name: len(v) for name, v in lists.items()}
    info["val_days"] = {loc: sorted(d) for loc, d in by_loc.items()}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    return pool, info


def build_renders(src, out):
    for sub in ("images", "labels", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ids = [f"{i:06d}" for i in range(N_RENDERS)]
    for i in ids:
        hardlink((Path(src) / "images" / f"{i}.jpg").resolve(), out / "images" / f"{i}.jpg")
        link((Path(src) / "meta" / f"{i}.json").resolve(), out / "meta" / f"{i}.json")
        (out / "labels" / f"{i}.txt").write_text((Path(src) / "labels_person" / f"{i}.txt").read_text())
    return ids


def build_set(out, parts):
    """parts: list of (source dir, stems, prefix)."""
    for sub in ("images", "labels", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for src, stems, prefix in parts:
        for s in stems:
            hardlink(src / "images" / f"{s}.jpg", out / "images" / f"{prefix}{s}.jpg")
            for sub, ext in (("labels", "txt"), ("meta", "json")):
                link((src / sub / f"{s}.{ext}").resolve(), out / sub / f"{prefix}{s}.{ext}")
            n += 1
    (out / "info.json").write_text(json.dumps({"images": n, "parts": [(str(p), len(s)) for p, s, _ in parts]}))
    return n


def main():
    ap = argparse.ArgumentParser()
    for k in ("real", "split", "manifest", "crowd", "visor"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--datasets", type=Path, default=Path(os.environ["WORK_ROOT"]) / "datasets")
    a = ap.parse_args()
    real = a.datasets / "person_real"
    pool, info = build_real(a, real)
    print("real:", {k: v for k, v in info.items() if k != "val_days"})
    rend = {}
    for name in ("crowd", "visor"):
        build_renders(getattr(a, name), a.datasets / "person_renders" / name)
        rend[name] = a.datasets / "person_renders" / name
    T = a.datasets / "train_sets"
    ids = [f"{i:06d}" for i in range(N_RENDERS)]
    for k in KS + [len(pool)]:
        stems = pool[:k]
        build_set(T / f"person_real_k{k}", [(real, stems, "")])
        for name in ("crowd", "visor"):
            build_set(T / f"person_{name}_k{k}", [(real, stems, ""), (rend[name], ids, f"{name}_")])
    for name in ("crowd", "visor"):
        build_set(T / f"person_{name}_only", [(rend[name], ids, f"{name}_")])
    print("sets: k =", KS + [len(pool)])


if __name__ == "__main__":
    main()
