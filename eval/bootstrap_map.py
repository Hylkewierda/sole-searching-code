"""Uncertainty of mAP50 differences between training conditions: a two-level bootstrap over seeds and test images.

The final runs give 5 seeds per condition, each scored on ~300 test images. A mean over seeds only shows the
training noise; the test set is also a sample. This script resamples both: per bootstrap round it draws the
test images with replacement (the same draw for every model) and, per condition, the seeds with replacement,
and recomputes mAP50. It reports the mean difference between two conditions with a 95% percentile interval
and the share of rounds in which the difference is <= 0 (a one-sided bootstrap p-value).

mAP50 is computed here (COCO-style, 101-point interpolation, "ignore" boxes as crowd regions), because the
bootstrap needs per-image matches. The script first checks that it reproduces the mAP50 of evaluate.py.

Example (from the labeling folder, like evaluate.py):
  python eval/bootstrap_map.py --gt data/eval/labels/export_cam2.json --doc-root data --ignore-label foot \
      --countable --preds data/eval/results_final_cam2_full/preds --report data/eval/results_final_cam2_countable/report.md \
      --compare mix_p9_4000_cam1_real50:mix_oct_real50 --out data/eval/results_final_cam2_countable/bootstrap.csv
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev


def match_image(gts, preds, thr=0.5):
    """COCO matching for one image. gts: list of (x1, y1, x2, y2, crowd); preds: list of (x1, y1, x2, y2, score).
    Returns scores, tp flags (1/0) of the counted predictions and the number of non-crowd ground truths."""
    preds = sorted(preds, key=lambda p: -p[4])
    real = [g for g in gts if not g[4]]
    crowd = [g for g in gts if g[4]]
    used = [False] * len(real)
    scores, tps = [], []
    for p in preds:
        best, bi = thr, -1
        for i, g in enumerate(real):
            if used[i]:
                continue
            v = ev.iou(p[:4], g[:4])
            if v >= best:
                best, bi = v, i
        if bi >= 0:
            used[bi] = True
            scores.append(p[4]); tps.append(1)
            continue
        # unmatched prediction on a crowd region (intersection over prediction area) is not counted
        if any(ev.ioa(p[:4], g[:4]) >= thr for g in crowd):
            continue
        scores.append(p[4]); tps.append(0)
    return scores, tps, len(real)


def average_precision(scores, tps, n_gt):
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    tp = np.cumsum(tps[order]); fp = np.cumsum(1 - tps[order])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]   # precision envelope
    q = np.zeros(101)
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    ok = idx < len(prec)
    q[ok] = prec[idx[ok]]
    return q.mean()


THRS = [0.5]   # IoU thresholds; --map5095 sets 0.50:0.95:0.05 (mAP is then the mean over thresholds)


def per_image(images, preds):
    """Per IoU threshold, per image: (scores array, tp array, n_gt) for one model."""
    return [per_image_at(images, preds, t) for t in THRS]


def per_image_at(images, preds, thr):
    out = []
    for im in images:
        gts = [(b["box"][0], b["box"][1], b["box"][0] + b["box"][2], b["box"][1] + b["box"][3], b["ignore"])
               for b in im["boxes"]]
        s, t, n = match_image(gts, preds[im["path"]], thr)
        out.append((np.array(s, float), np.array(t, float), n))
    return out


def map_of(rows_t, idx):
    return float(np.mean([map_at(rows, idx) for rows in rows_t]))


def map_at(rows, idx):
    s = np.concatenate([rows[i][0] for i in idx]); t = np.concatenate([rows[i][1] for i in idx])
    return average_precision(s, t, sum(rows[i][2] for i in idx))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--doc-root", type=Path)
    ap.add_argument("--ignore-label", action="append", default=[])
    ap.add_argument("--countable", action="store_true")
    ap.add_argument("--preds", required=True, type=Path, help="folder with <model>_s<seed>/predictions.json")
    ap.add_argument("--report", type=Path, help="report.md of evaluate.py, to check the mAP50 values")
    ap.add_argument("--compare", action="append", required=True, metavar="A:B", help="condition A minus condition B")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--map5095", action="store_true", help="mAP50-95 (mean over IoU 0.50:0.95) instead of mAP50")
    args = ap.parse_args()
    global THRS
    if args.map5095:
        THRS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    if args.doc_root:
        ev.DOC_ROOT = args.doc_root.resolve()
    ev.IGNORE_LABELS.update(args.ignore_label)

    images = ev.load_ground_truth(args.gt)
    if args.countable:
        for im in images:
            for b in im["boxes"]:
                if b["countable"] == "no":
                    b["ignore"] = True
    conds = sorted({c for spec in args.compare for c in spec.split(":")})
    models = {c: sorted(p.name for p in args.preds.iterdir() if re.fullmatch(rf"{re.escape(c)}_s\d", p.name))
              for c in conds}
    rows = {}
    for c, names in models.items():
        if not names:
            sys.exit(f"no predictions for {c} in {args.preds}")
        for n in names:
            preds = ev.load_predictions(args.preds / n / "predictions.json", images, args.out.parent, n)
            rows[n] = per_image(images, preds)

    all_idx = np.arange(len(images))
    if args.report:
        col = 3 if args.map5095 else 2
        ref = {m.group(1): float(m.group(col)) for l in args.report.read_text().splitlines()
               if (m := re.match(r"\| (\S+) \| ([0-9.]+) \| ([0-9.]+) \|", l))}
        diffs = [abs(map_of(rows[n], all_idx) - ref[n]) for n in rows if n in ref]
        print(f"check against {args.report.name}: {len(diffs)} models, max |diff| {max(diffs):.4f}")
        if max(diffs) > 0.01:
            sys.exit("mAP here differs from evaluate.py by more than 0.01; fix before trusting the bootstrap")

    rng = np.random.default_rng(args.seed)
    boot = {spec: [] for spec in args.compare}
    for _ in range(args.rounds):
        idx = rng.choice(all_idx, len(all_idx))
        cache = {}
        def cond_mean(c):
            seeds = rng.choice(models[c], len(models[c]))
            vals = []
            for n in seeds:
                if n not in cache:
                    cache[n] = map_of(rows[n], idx)
                vals.append(cache[n])
            return np.mean(vals)
        for spec in args.compare:
            a, b = spec.split(":")
            boot[spec].append(cond_mean(a) - cond_mean(b))

    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["A", "B", "mean_A", "mean_B", "diff", "ci_low", "ci_high", "p_diff_le_0", "rounds"])
        for spec in args.compare:
            a, b = spec.split(":")
            ma = np.mean([map_of(rows[n], all_idx) for n in models[a]])
            mb = np.mean([map_of(rows[n], all_idx) for n in models[b]])
            d = np.array(boot[spec])
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = (d <= 0).mean()
            w.writerow([a, b, f"{ma:.3f}", f"{mb:.3f}", f"{ma - mb:+.3f}", f"{lo:+.3f}", f"{hi:+.3f}", f"{p:.4f}", args.rounds])
            print(f"{a} - {b}: {ma - mb:+.3f} [{lo:+.3f}, {hi:+.3f}]  P(diff<=0) = {p:.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
