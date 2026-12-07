"""Build a training folder (images/ labels/ meta/ info.json) with real file copies, for the share,
which does not support symlinks. Same selection as build_train_sets.py: all images of
a render folder (prefix syn_) plus the first k frames of a real pool in draw order ("order" in the pool's
meta), so the real subsets are nested (50 in 200 in 1000). Meta files carry a prefixed scene id so
synthetic and real scenes never collide in the val split.

  python train/build_train_set_files.py --name p9_4000_cam1_real50 --synthetic v1_p9_4000 \
      --pool $DATA_ROOT/datasets/pool_oct6_9/woonkamer --real 50
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths   # sets are written to DATA_ROOT/datasets/train_sets


def copy(src: Path, dst: Path):
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def add(out, img, name, scene):
    copy(img, out / "images" / f"{name}.jpg")
    label = img.parent.parent / "labels" / f"{img.stem}.txt"
    if label.exists():   # frames without shoes may have no label file; YOLO treats them as background
        copy(label, out / "labels" / f"{name}.txt")
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / f"{name}.json").write_text(json.dumps({"scene": scene}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--synthetic", type=Path, help="render folder (relative to DATA_ROOT/renders), included in full")
    ap.add_argument("--pool", type=Path, help="real pool folder (images/ labels/ meta/)")
    ap.add_argument("--real", type=int, default=0, help="first k pool frames in draw order")
    args = ap.parse_args()
    paths.require_data_root()
    out = paths.DATASETS / "train_sets" / args.name
    if (out / "info.json").exists():
        sys.exit(f"{out} already exists; not rebuilt")
    n_syn = n_real = 0
    if args.synthetic:
        syn = paths.data_path(args.synthetic, paths.RENDERS)
        for img in sorted((syn / "images").glob("*.jpg")):
            meta = json.loads((syn / "meta" / f"{img.stem}.json").read_text())
            add(out, img, f"syn_{img.stem}", f"syn_{meta['scene']}")
            n_syn += 1
    if args.real:
        metas = [(json.loads(p.read_text()), p) for p in (args.pool / "meta").glob("*.json")]
        for meta, p in sorted(metas, key=lambda x: x[0]["order"])[: args.real]:
            add(out, args.pool / "images" / f"{p.stem}.jpg", p.stem, meta["scene"])
            n_real += 1
        if n_real < args.real:   # as on the Mac: the camera-1 pool of 6-9 Oct has 988 frames, so "1000" is 988
            print(f"note: pool has only {n_real} frames, asked for {args.real}")
    (out / "info.json").write_text(json.dumps({"synthetic": str(args.synthetic) if args.synthetic else None,
                                               "pool": str(args.pool) if args.pool else None,
                                               "n_synthetic": n_syn, "n_real": n_real,
                                               "real_labels": "OWLv2 pseudo-labels, conf >= 0.205"}, indent=1))
    print(f"{args.name}: {n_syn} synthetic + {n_real} real")


if __name__ == "__main__":
    main()
