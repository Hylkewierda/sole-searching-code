"""mAP50 curves over a size axis (number of renders, number of real frames) with a two-level bootstrap interval
per point, for the figures of the scaling and mixing curves.

Per bootstrap round the test images are drawn with replacement (the same draw for every condition) and, per
condition, the seeds with replacement, as in bootstrap_map.py; each point gets the mean mAP50 over its seeds and
the 2.5-97.5% interval of the bootstrap means. A series is a condition name with {n} for the size; sizes without
predictions are left out, so the same command works on a partly finished run. A reference line (--hline) is a
condition without a size, drawn as a horizontal band (e.g. the renders alone in the mixing curve, k = 0, which a
log axis cannot show).

Example (from the labeling folder, like evaluate.py):
  python eval/curve_map.py --gt data/eval/labels/export_cam2.json --doc-root data --ignore-label foot --countable \
      --preds data/eval/results_final_scaling_cam2_full/preds --report data/eval/results_final_scaling_cam2_countable/report.md \
      --series "renders alone=p9_{n}" --series "renders + 50 camera 2=mix_p9_{n}_cam2_real50" \
      --x 200 500 1000 2000 4000 5000 10000 20000 --out data/eval/results_final_scaling_cam2_countable/curve.csv
Plot one or more curve.csv files as panels:
  python eval/curve_map.py --plot a/curve.csv b/curve.csv --titles "Camera 1" "Camera 2" --xlabel "renders" \
      --png figure.png
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from bootstrap_map import map_of, per_image


def compute(args):
    if args.doc_root:
        ev.DOC_ROOT = args.doc_root.resolve()
    ev.IGNORE_LABELS.update(args.ignore_label)
    images = ev.load_ground_truth(args.gt)
    if args.countable:
        for im in images:
            for b in im["boxes"]:
                if b["countable"] == "no":
                    b["ignore"] = True
    points = []   # (series, x, condition)
    for spec in args.series:
        label, pattern = spec.rsplit("=", 1)
        points += [(label, x, pattern.format(n=x)) for x in args.x]
    for spec in args.hline:
        label, cond = spec.rsplit("=", 1)
        points.append((label, "", cond))
    models = {}
    for _, _, c in points:
        models[c] = sorted(p.name for p in args.preds.iterdir() if re.fullmatch(rf"{re.escape(c)}_s\d", p.name))
    missing = [c for c, m in models.items() if not m]
    if missing:
        print("no predictions (left out):", " ".join(missing))
    points = [p for p in points if models[p[2]]]
    rows = {}
    for c in {p[2] for p in points}:
        for n in models[c]:
            preds = ev.load_predictions(args.preds / n / "predictions.json", images, args.out.parent, n)
            rows[n] = per_image(images, preds)

    all_idx = np.arange(len(images))
    if args.report:
        ref = {m.group(1): float(m.group(2)) for l in args.report.read_text().splitlines()
               if (m := re.match(r"\| (\S+) \| ([0-9.]+) \|", l))}
        diffs = [abs(map_of(rows[n], all_idx) - ref[n]) for n in rows if n in ref]
        print(f"check against {args.report.name}: {len(diffs)} models, max |diff| {max(diffs):.4f}")
        if max(diffs) > 0.01:
            sys.exit("mAP50 here differs from evaluate.py by more than 0.01; fix before trusting the bootstrap")

    rng = np.random.default_rng(args.seed)
    boot = {c: [] for c in models if models[c]}
    for _ in range(args.rounds):
        idx = rng.choice(all_idx, len(all_idx))
        cache = {}
        for c in boot:
            vals = []
            for n in rng.choice(models[c], len(models[c])):
                if n not in cache:
                    cache[n] = map_of(rows[n], idx)
                vals.append(cache[n])
            boot[c].append(np.mean(vals))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "x", "condition", "seeds", "mean", "ci_low", "ci_high", "rounds"])
        for label, x, c in points:
            m = np.mean([map_of(rows[n], all_idx) for n in models[c]])
            lo, hi = np.percentile(boot[c], [2.5, 97.5])
            w.writerow([label, x, c, len(models[c]), f"{m:.3f}", f"{lo:.3f}", f"{hi:.3f}", args.rounds])
            print(f"{label:30s} {str(x):>6s} {m:.3f} [{lo:.3f}, {hi:.3f}]  ({len(models[c])} seeds)")
    print(f"wrote {args.out}")


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(args.plot)
    cols = min(n, 4); rows = -(-n // cols)   # at most 4 panels per row
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (ax, path) in enumerate(zip(axes.flat, args.plot)):
        recs = list(csv.DictReader(Path(path).open()))
        series = list(dict.fromkeys(r["series"] for r in recs))
        for j, s in enumerate(series):
            rs = [r for r in recs if r["series"] == s]
            col = colors[j % len(colors)]
            if rs[0]["x"] == "":   # reference line without a size
                r = rs[0]
                ax.axhline(float(r["mean"]), color=col, ls="--", lw=1.2, label=s)
                ax.axhspan(float(r["ci_low"]), float(r["ci_high"]), color=col, alpha=0.12, lw=0)
                continue
            x = np.array([float(r["x"]) for r in rs])
            m, lo, hi = (np.array([float(r[k]) for r in rs]) for k in ("mean", "ci_low", "ci_high"))
            ax.plot(x, m, "o-", color=col, ms=4, lw=1.5, label=s)
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        if args.xscale == "log":
            ax.set_xscale("log")
        xs = sorted({float(r["x"]) for r in recs if r["x"] != ""})   # the sizes themselves as ticks, not 10^k
        ax.set_xticks(xs, [f"{v:g}" for v in xs], rotation=45, fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel(args.xlabel)
        if args.titles:
            ax.set_title(args.titles[i])
        ax.grid(alpha=0.3)
        if i % cols == 0:
            ax.set_ylabel("mAP50")
    axes[0][0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(args.png, dpi=200)
    print(f"wrote {args.png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path)
    ap.add_argument("--doc-root", type=Path)
    ap.add_argument("--ignore-label", action="append", default=[])
    ap.add_argument("--countable", action="store_true")
    ap.add_argument("--preds", type=Path, help="folder with <model>_s<seed>/predictions.json")
    ap.add_argument("--report", type=Path, help="report.md of evaluate.py, to check the mAP50 values")
    ap.add_argument("--series", action="append", default=[], metavar="LABEL=CONDITION_{n}")
    ap.add_argument("--hline", action="append", default=[], metavar="LABEL=CONDITION")
    ap.add_argument("--x", nargs="+", default=[], help="sizes substituted for {n}")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="curve.csv")
    ap.add_argument("--plot", nargs="+", help="curve.csv files, one panel each (instead of computing)")
    ap.add_argument("--titles", nargs="+")
    ap.add_argument("--xlabel", default="training images")
    ap.add_argument("--xscale", choices=["log", "linear"], default="log")
    ap.add_argument("--png", type=Path)
    args = ap.parse_args()
    if args.plot:
        if not args.png:
            sys.exit("--plot needs --png")
        plot(args)
    else:
        if not (args.gt and args.preds and args.out and (args.series or args.hline)):
            sys.exit("needs --gt, --preds, --out and --series or --hline")
        compute(args)


if __name__ == "__main__":
    main()
