"""Learning curve of M3 over rendered sites on the real pairs (runs/reid_sites_curve.sh) and other groups of 8 sites
(runs/reid_sites_groups.sh): place 1 and top 5 per point, mean (min-max) over the seeds, and the paired gap of each
point to all sites (reid/real_checks.py).

    python -m reid.real_curve <dir> --models $WORK_ROOT/models

Writes <dir>/eval/sites_curve.md and sites_curve.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reid.real_checks import SEEDS, embeddings, paired_gap, ranks

FULL = "60"
POINTS = ("8", "15", "30", FULL, "8+8", "8+16", "8+24", "8+32")


def weights(models, crop, point):
    """Point "8" is the first 8 sites, "8+16" the 8 sites after the first 16, FULL all sites."""
    n, _, skip = point.partition("+")
    folder, name = ("reid_v1", f"m3_{crop}") if point == FULL else \
        ("reid_v1_sites", f"m3_{crop}_n{n}" + (f"k{skip}" if skip else ""))
    return [models / folder / f"{name}_s{s}" / "model.pt" for s in SEEDS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--max-dwell", type=float, default=60, help="minutes (gallery 'window')")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    passages = json.loads((args.dir / "passages.json").read_text())
    labels = json.loads((args.dir / "matches.json").read_text())
    index = {p["id"]: i for i, p in enumerate(passages)}
    gallery = [p for p in passages if p["camera"] == "in"]
    queries = [(p, set(labels[p["id"]]["match"])) for p in passages if p["camera"] == "out"
               and labels.get(p["id"], {}).get("label") == "match"]
    views = {"window": lambda q, m: [p for p in gallery if p["t1"] <= q["t0"] and p["t0"] >= q["t0"] - 60 * args.max_dwell],
             "all": lambda q, m: gallery}
    rank = {}
    for crop in "DA":
        for point in POINTS:
            for w in weights(args.models, crop, point):
                feats, ok = embeddings(passages, args.dir, crop, "m3", w)
                for view, pick in views.items():
                    rank.setdefault((view, crop, point), []).append(ranks(queries, pick, feats, ok, index)[0])
    rank = {k: np.stack(v) for k, v in rank.items()}
    rng = np.random.default_rng(args.seed)
    lines = [f"# Rendered sites against the real pairs: {len(queries)} queries, mean (min-max) over seeds", "",
             "Gap: to the same crop with all 60 sites, paired, [95%].", "",
             "| view | crop | sites | place 1 | top 5 | gap place 1 | gap top 5 |", "|---|---|---|---|---|---|---|"]
    out = {}
    for (view, crop, point), r in rank.items():
        cells = []
        for top in (1, 5):
            v = (r < top).astype(float)
            per = v.mean(1)
            cells.append(f"{per.mean():.3f} ({per.min():.2f}-{per.max():.2f})")
            out[f"{view}/{crop}/{point}/top{top}"] = per.tolist()
        gaps = []
        for top in (1, 5):
            g, lo, hi = paired_gap((r < top).astype(float), (rank[view, crop, FULL] < top).astype(float), rng)
            gaps.append(f"{g:+.3f} [{lo:+.2f}, {hi:+.2f}]{' clear' if lo > 0 or hi < 0 else ''}")
        lines.append(f"| {view} | {crop} | {point} | {cells[0]} | {cells[1]} | {gaps[0]} | {gaps[1]} |")
    (args.dir / "eval" / "sites_curve.md").write_text("\n".join(lines) + "\n")
    (args.dir / "eval" / "sites_curve.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
