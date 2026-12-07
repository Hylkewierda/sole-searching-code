"""One table over all re-identification results in a folder (results_<name>.json from reid/evaluate.py).
Conditions whose name ends in _s<seed> are grouped over the seeds: mean (min-max over seeds). A single run
shows its value with the 95% bootstrap interval over query identities.

    python -m reid.collect <eval>/reid_v1 > summary.md
    python -m reid.collect <eval>/reid_v1 --png rank1.png --chance-site 0.127 --chance-pooled 0.0064

With --png also a figure of rank-1 per crop, one panel per gallery: single runs as a bar with its interval,
seeded runs as the mean with one dot per seed. --chance-* draw the rank-1 of a random ranking (the number of
identities per gallery is not in the results files).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

METRICS = ("rank-1", "rank-5", "mAP", "rank-1 same shoe in site", "rank-1 same person in site",
           "rank-1 same model other colour in site", "rank-1 only legs differ in site",
           "rank-1 only clothes differ in site")   # the last three only in v2 results
CROPS = {"A": "A\none shoe", "B": "B\nshoe + hem", "C": "C\npair", "D": "D\npair + legs"}
METHODS = {"m0": ("M0 colour histogram", "#2a78d6"), "m1": ("M1 DINOv2, no training", "#eb6834"),
           "m3": ("M3 DINOv2 fine-tuned on renders", "#1baf7a")}


def plot(groups, png, chance):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    width = 0.26
    for ax, gallery, title in zip(axes, ("site", "pooled"), ("Gallery: own site", "Gallery: all test sites")):
        for ci, crop in enumerate(CROPS):
            for mi, (method, (label, color)) in enumerate(METHODS.items()):
                runs = [r for (g, c, b), rs in groups.items() for r in rs
                        if g == gallery and c == crop and b.split("_")[0] == method]
                if not runs:
                    continue
                x = ci + (mi - 1) * width
                v = np.array([r["rank-1"]["value"] for r in runs])
                ax.bar(x, v.mean(), width - 0.03, color=color, label=label if ci == 0 or method == "m3" else None)
                if len(runs) == 1:
                    lo, hi = runs[0]["rank-1"]["ci"]
                    ax.errorbar(x, v[0], [[v[0] - lo], [hi - v[0]]], color="#3d3d3a", lw=1, capsize=2)
                else:
                    ax.scatter(np.full(len(v), x), v, s=9, color="#3d3d3a", zorder=3)
                    ax.annotate(f"{v.mean():.2f}", (x, v.max()), xytext=(0, 3), textcoords="offset points",
                                ha="center", fontsize=8, color="#3d3d3a")
        if chance.get(gallery):
            ax.axhline(chance[gallery], color="#8a8a85", lw=1, ls="--", label="random ranking")
        ax.set_xticks(range(len(CROPS)), CROPS.values(), fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e6e6e3", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("rank-1 (camera B to camera A)")
    handles, labels = axes[0].get_legend_handles_labels()
    keep = dict(zip(labels, handles))
    fig.legend(keep.values(), keep.keys(), loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(png, dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--png", type=Path, help="also draw rank-1 per crop to this file")
    ap.add_argument("--chance-site", type=float)
    ap.add_argument("--chance-pooled", type=float)
    args = ap.parse_args()
    groups = {}
    for f in sorted(args.folder.glob("results_*.json")):
        base = re.sub(r"_s\d+$", "", f.stem[len("results_"):])
        for key, res in json.loads(f.read_text()).items():
            crop, gallery = key.split("/")
            groups.setdefault((gallery, crop, base), []).append(res)
    print(f"# Re-identification on {args.folder.name}\n\nSingle run: value [95% bootstrap interval]. "
          "Several seeds: mean (min-max over seeds).\n")
    metrics = [m for m in METRICS if any(m in r for rs in groups.values() for r in rs)]
    print("| gallery | crop | method | runs | " + " | ".join(metrics) + " |")
    print("|" + "---|" * (4 + len(metrics)))
    for (gallery, crop, base), runs in sorted(groups.items()):
        cells = []
        for m in metrics:
            if any(m not in r for r in runs):
                cells.append("-")
                continue
            v = np.array([r[m]["value"] for r in runs], dtype=float)
            if len(runs) == 1:
                lo, hi = runs[0][m]["ci"]
                cells.append(f"{v[0]:.3f} [{lo:.2f}, {hi:.2f}]")
            else:
                cells.append(f"{np.nanmean(v):.3f} ({np.nanmin(v):.2f}-{np.nanmax(v):.2f})")
        print(f"| {gallery} | {crop} | {base} | {len(runs)} | " + " | ".join(cells) + " |")
    if args.png:
        plot(groups, args.png, {"site": args.chance_site, "pooled": args.chance_pooled})


if __name__ == "__main__":
    main()
