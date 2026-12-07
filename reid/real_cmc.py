"""CMC curve and mAP on the real store pairs, from the cached passage features only (no model is loaded).

The proposal promised rank-1, CMC and mAP (Zheng et al. 2015); so far only place 1 and top 5 were reported. This
script adds the full CMC curve (rank 1-20) and mAP for the conditions whose features are cached in <dir>/eval/feats:
M1 (untrained DINOv2), renders v1 (M3), renders with camera roles (E5a) and, where present, real pairs only and
renders + real pairs (E3). Same queries and galleries as reid.real_checks: exit passages labelled "match", entrance
passages of the hour before ("window") or of all days ("all"), no time. mAP: average precision over all correct
entrance passages of a query (a walker cut into pieces has several), mean over queries; mean over seeds.

    python -m reid.real_cmc <dir> [--png <file>]

Writes <dir>/eval/real_cmc.md and real_cmc.json. Descriptive: no new choice is made from it.
"""

import argparse
import json
from pathlib import Path

import numpy as np

CONDITIONS = {   # label: cache file stems (one per seed)
    "M1 crop A (no training)": ["m1_A"],
    "M1 crop D (no training)": ["m1_D"],
    "renders crop A": [f"m3_A_s{s}" for s in range(5)],
    "renders crop D": [f"m3_D_s{s}" for s in range(5)],
    "renders roles crop D": [f"m3roles_D_s{s}" for s in range(5)],
    "85 real pairs only, crop D": [f"real_D_n85_s{s}" for s in range(5)],
    "renders + 85 real pairs, crop D": [f"mix_D_n85_s{s}" for s in range(5)],
}
TOP = 20


def scores(queries, pick, feats, ok, index):
    """Per query: rank of the first correct passage (or None) and its average precision."""
    out = []
    for q, match in queries:
        ids = [p["id"] for p in pick(q) if ok[index[p["id"]]]]
        hit = np.array([i in match for i in ids], dtype=bool)
        if not ok[index[q["id"]]] or not hit.any():
            out.append((None, 0.0))
            continue
        sims = feats[[index[i] for i in ids]] @ feats[index[q["id"]]]
        h = hit[np.argsort(-sims, kind="stable")]
        pos = np.nonzero(h)[0]
        ap = float(np.mean((np.arange(len(pos)) + 1) / (pos + 1)))
        out.append((int(pos[0]), ap))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--max-dwell", type=float, default=60)
    ap.add_argument("--png", type=Path)
    args = ap.parse_args()
    passages = json.loads((args.dir / "passages.json").read_text())
    labels = json.loads((args.dir / "matches.json").read_text())
    index = {p["id"]: i for i, p in enumerate(passages)}
    gallery = [p for p in passages if p["camera"] == "in"]
    queries = [(p, set(labels[p["id"]]["match"])) for p in passages
               if p["camera"] == "out" and labels.get(p["id"], {}).get("label") == "match"]
    views = {"window": lambda q: [p for p in gallery if p["t1"] <= q["t0"] and p["t0"] >= q["t0"] - 60 * args.max_dwell],
             "all": lambda q: gallery}
    cache = args.dir / "eval" / "feats"

    js = {"queries": len(queries), "top": TOP, "results": {}}
    for name, stems in CONDITIONS.items():
        if not all((cache / f"{s}.npz").exists() for s in stems):
            continue
        for view, pick in views.items():
            cmc, maps = [], []
            for s in stems:
                d = np.load(cache / f"{s}.npz")
                res = scores(queries, pick, d["feats"], d["ok"], index)
                r = np.array([x[0] if x[0] is not None else 10 ** 6 for x in res])
                cmc.append([(r < k).mean() for k in range(1, TOP + 1)])
                maps.append(np.mean([x[1] for x in res]))
            js["results"][f"{name}/{view}"] = {"cmc": np.mean(cmc, 0).tolist(), "map": float(np.mean(maps)),
                                               "map_seeds": [float(m) for m in maps]}

    lines = [f"# CMC and mAP on real pairs, {len(queries)} queries ({args.dir})", "",
             "Mean over seeds (M1: one run). No time. Hour = entrance passages of the hour before; all = all days.", ""]
    for view, title in (("window", "hour before"), ("all", "all days")):
        lines += [f"## {title}", "", "| condition | rank 1 | rank 5 | rank 10 | rank 20 | mAP |", "|---|---|---|---|---|---|"]
        for name in CONDITIONS:
            r = js["results"].get(f"{name}/{view}")
            if r:
                c = r["cmc"]
                lines.append(f"| {name} | {c[0]:.3f} | {c[4]:.3f} | {c[9]:.3f} | {c[19]:.3f} | {r['map']:.3f} |")
        lines.append("")
    (args.dir / "eval" / "real_cmc.md").write_text("\n".join(lines))
    (args.dir / "eval" / "real_cmc.json").write_text(json.dumps(js, indent=1))
    print("\n".join(lines))

    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        style = {"M1 crop D (no training)": ("#9a9a9a", "--"), "renders crop D": ("#2a7f62", "-"),
                 "renders roles crop D": ("#1f5fa8", "-"), "85 real pairs only, crop D": ("#b5651d", "-"),
                 "renders + 85 real pairs, crop D": ("#7b3fa0", "-")}
        for ax, (view, title) in zip(axes, (("window", "hour before (about 25 candidates)"), ("all", "all days"))):
            for name, (col, ls) in style.items():
                r = js["results"].get(f"{name}/{view}")
                if r:
                    ax.plot(range(1, TOP + 1), r["cmc"], color=col, ls=ls, marker="o", ms=3,
                            label=f"{name.replace(', crop D', '').replace(' crop D', '')} (mAP {r['map']:.2f})")
            ax.set_title(title); ax.set_xlabel("rank"); ax.set_xticks([1, 5, 10, 15, 20]); ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="lower right")
        axes[0].set_ylabel("correct entrance within rank")
        axes[0].set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(args.png, dpi=150)
        print(f"wrote {args.png}")


if __name__ == "__main__":
    main()
