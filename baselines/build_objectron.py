"""Build the Objectron shoe sets for the mixing experiment on an existing public dataset (supervisor, 26 Oct 2026).

Objectron (Ahmadyan et al., CVPR 2021; license C-UDA-1.0: computational use, results and models unrestricted)
has 2116 shoe videos filmed with a handheld phone, mostly from above. The tf.Example records hold one frame
each (480x640 PNG) with 9 projected keypoints per shoe (centre + 8 corners of the 3D box, normalised 0-1).
A 2D box is min/max over the 8 corners, clipped to the image: a little looser than the visible shoe, so
report mAP50.

Downloads a few shuffled shards (each ~175 MB, frames of many videos), keeps ONE frame per video and writes:
  <out>/pool/{images,labels,meta}   train videos, draw order in meta (as the camera pools), for
                                    train/build_train_set_files.py --pool <out>/pool --real k
  <out>/val/{images,labels}, val_list.txt   train videos from other batches (same phone/shoe owner never
                                    in both), to pick best.pt (train_yolo.py --val-list)
  <out>/test/images, gt.json        official test videos, Label Studio export format for eval/evaluate.py
                                    (--doc-root <out>)
  <out>/build.json                  shards, seed, counts

  python baselines/build_objectron.py --shards-train 12 --shards-test 4
  # ws6 has no internet access: build on the Mac with --delete-raw and copy <out> without raw/ to ws6
"""

import argparse
import io
import json
import random
import struct
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths

BASE = "https://storage.googleapis.com/objectron/v1/records_shuffled/shoe"
N_SHARDS = {"train": 1012, "test": 424}
MIN_SIDE = 0.02   # boxes thinner than 2% of the image after clipping are dropped (corners mostly outside)


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i


def fields(b):
    i, out = 0, []
    while i < len(b):
        k, i = varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 2:
            n, i = varint(b, i); v = b[i:i + n]; i += n
        elif w == 5:
            v = b[i:i + 4]; i += 4
        elif w == 1:
            v = b[i:i + 8]; i += 8
        else:
            raise ValueError(f"wire type {w}")
        out.append((f, w, v))
    return out


def parse_example(ex):
    """tf.Example -> {feature name: list of bytes | floats | ints} (no TensorFlow needed)."""
    feats = {}
    for _, _, entry in fields(fields(ex)[0][2]):
        e = fields(entry)
        key = e[0][2].decode()
        kind, _, payload = fields(e[1][2])[0]
        vals = []
        for f, w, x in fields(payload):
            if kind == 1:
                vals.append(x)
            elif kind == 2:
                vals += [struct.unpack("<f", x[j:j + 4])[0] for j in range(0, len(x), 4)] if w == 2 else [struct.unpack("<f", x)[0]]
            else:
                if w == 2:
                    j = 0
                    while j < len(x):
                        v, j = varint(x, j); vals.append(v)
                else:
                    vals.append(x)
        feats[key] = vals
    return feats


def records(path):
    data = path.read_bytes()
    pos = 0
    while pos + 12 <= len(data):
        n = struct.unpack("<Q", data[pos:pos + 8])[0]
        yield data[pos + 12:pos + 12 + n]
        pos += 12 + n + 4


def boxes_of(f):
    pts, n_inst = f["point_2d"], f["instance_num"][0]
    per = f.get("point_num", [9] * n_inst)
    out, k = [], 0
    for i in range(n_inst):
        corners = [pts[3 * j:3 * j + 2] for j in range(k + 1, k + per[i])]   # skip the centre (first point)
        k += per[i]
        xs = [min(max(c[0], 0.0), 1.0) for c in corners]; ys = [min(max(c[1], 0.0), 1.0) for c in corners]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        if x2 - x1 >= MIN_SIDE and y2 - y1 >= MIN_SIDE:
            out.append((x1, y1, x2, y2))
    return out


def download(split, idx, raw):
    name = f"shoe_{split}-{idx:05d}-of-{N_SHARDS[split]:05d}"
    dst = raw / name
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(f"{BASE}/{name}", tmp)
        tmp.rename(dst)
    return dst


def collect(split, n_shards, raw, rng, delete_raw=False):
    """One random frame per video over the downloaded shards (reservoir sampling, so only one frame per
    video is kept in memory): {video: feats}."""
    shards = sorted(rng.sample(range(N_SHARDS[split]), n_shards))
    keep, seen = {}, defaultdict(int)
    for s in shards:
        path = download(split, s, raw)
        for ex in records(path):
            f = parse_example(ex)
            v = f["image/filename"][0].decode()
            seen[v] += 1
            if rng.random() < 1 / seen[v]:
                keep[v] = f
        if delete_raw:   # disk-saving mode (Mac): the shard is not needed after parsing
            path.unlink()
        print(f"{split} shard {s}: {len(keep)} videos so far")
    return shards, dict(sorted(keep.items()))


def write(f, folder, name):
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    Image.open(io.BytesIO(f["image/encoded"][0])).convert("RGB").save(folder / "images" / f"{name}.jpg", quality=92)
    bx = boxes_of(f)
    (folder / "labels" / f"{name}.txt").write_text(
        "".join(f"0 {(a + c) / 2:.6f} {(b + d) / 2:.6f} {c - a:.6f} {d - b:.6f}\n" for a, b, c, d in bx))
    return bx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-train", type=int, default=12)
    ap.add_argument("--shards-test", type=int, default=4)
    ap.add_argument("--val-fraction", type=float, default=0.15, help="share of train batches used for validation")
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--delete-raw", action="store_true", help="delete each shard after parsing (little disk space)")
    args = ap.parse_args()
    out = args.out or paths.DATASETS / "objectron_shoe"
    raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    tr_shards, train = collect("train", args.shards_train, raw, rng, args.delete_raw)
    te_shards, test = collect("test", args.shards_test, raw, rng, args.delete_raw)
    batches = sorted({v.split("/")[1] for v in train})
    val_batches = set(rng.sample(batches, max(1, round(len(batches) * args.val_fraction))))

    pool_videos = [v for v in train if v.split("/")[1] not in val_batches]
    rng.shuffle(pool_videos)
    for order, v in enumerate(pool_videos):
        name = v.replace("/", "_")
        write(train[v], out / "pool", name)
        (out / "pool" / "meta").mkdir(parents=True, exist_ok=True)
        (out / "pool" / "meta" / f"{name}.json").write_text(json.dumps({"scene": f"obj_{name}", "order": order, "video": v}))
    val_list = []
    for v in sorted(v for v in train if v.split("/")[1] in val_batches):
        name = v.replace("/", "_")
        write(train[v], out / "val", name)
        val_list.append(str((out / "val" / "images" / f"{name}.jpg").resolve()))
    (out / "val" / "val_list.txt").write_text("\n".join(val_list) + "\n")

    tasks = []
    test_videos = sorted(test)
    rng.shuffle(test_videos)
    for v in test_videos[:args.n_test]:
        name = v.replace("/", "_")
        f = test[v]
        bx = write(f, out / "test", name)
        w, h = f["image/width"][0], f["image/height"][0]
        tasks.append({"data": {"image": f"/data/local-files/?d=test/images/{name}.jpg", "location": "objectron", "date": "test"},
                      "annotations": [{"result": [{"id": f"{name}_{i}", "type": "rectanglelabels", "from_name": "label", "to_name": "image",
                                                   "original_width": w, "original_height": h,
                                                   "value": {"x": a * 100, "y": b * 100, "width": (c - a) * 100, "height": (d - b) * 100,
                                                             "rectanglelabels": ["shoe"]}} for i, (a, b, c, d) in enumerate(bx)]}]})
    (out / "test" / "gt.json").write_text(json.dumps(tasks))
    info = {"source": BASE, "license": "C-UDA-1.0", "seed": args.seed, "train_shards": tr_shards, "test_shards": te_shards,
            "val_batches": sorted(val_batches), "n_pool": len(pool_videos), "n_val": len(val_list), "n_test": len(tasks),
            "one frame per video": True, "box": "min/max of the 8 projected 3D-box corners, clipped"}
    (out / "build.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k.startswith("n_")}))


if __name__ == "__main__":
    main()
