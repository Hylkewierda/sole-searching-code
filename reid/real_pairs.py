"""E3: renders + k real pairs against real only, scored on the test days.

Conditions, crop D, 5 seeds: "renders" = M3 on the v1 renders (reid_v1/m3_D_s*), "real n" = DINOv2 fine-tuned on n
real pairs (reid_e3/real_D_n{n}_s*), "renders + real n" = M3 fine-tuned on the same n pairs (reid_e3/mix_D_n{n}_s*),
and M1 (untrained DINOv2) as reference. Main number: place 1 in the hour before, no time. Secondary, not a result:
the same with the fixed weight of time of the development set.

    python -m reid.real_pairs <test dir> --models $WORK_ROOT/models --per-minute-from <dev dir>/eval/time_weight.json

Writes <dir>/eval/real_pairs.md and real_pairs.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reid.real_checks import SEEDS, auroc, embeddings, open_set, paired_gap, ranks
from reid.real_time import time_ranks

NS = (20, 40, 85)
CROP = "D"


def conditions(models):
    """Condition name -> model.pt per seed (None for M1)."""
    out = {"M1 (no training)": [None], "renders": [models / "reid_v1" / f"m3_{CROP}_s{s}" / "model.pt" for s in SEEDS]}
    for n in NS:
        out[f"real {n}"] = [models / "reid_e3" / f"real_{CROP}_n{n}_s{s}" / "model.pt" for s in SEEDS]
        out[f"renders + real {n}"] = [models / "reid_e3" / f"mix_{CROP}_n{n}_s{s}" / "model.pt" for s in SEEDS]
    return out


def comparisons():
    """(a, b) pairs fixed in the plan."""
    pairs = [(f"renders + real {n}", f"real {n}") for n in NS]
    pairs += [(f"renders + real {n}", "renders") for n in NS]
    return pairs + [("real 85", "renders")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--per-minute-from", type=Path, required=True)
    ap.add_argument("--max-dwell", type=float, default=60, help="minutes (gallery 'window')")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    per_minute = json.loads(args.per_minute_from.read_text())["per_minute"][CROP]
    passages = json.loads((args.dir / "passages.json").read_text())
    labels = json.loads((args.dir / "matches.json").read_text())
    index = {p["id"]: i for i, p in enumerate(passages)}
    gallery = [p for p in passages if p["camera"] == "in"]
    out_ = [p for p in passages if p["camera"] == "out"]
    label = lambda p: labels.get(p["id"], {}).get("label")   # noqa: E731
    queries = [(p, set(labels[p["id"]]["match"])) for p in out_ if label(p) == "match"]
    exits = queries + [(p, set()) for p in out_ if label(p) == "none"]
    window = lambda q, m: [p for p in gallery if p["t1"] <= q["t0"] and p["t0"] >= q["t0"] - 60 * args.max_dwell]  # noqa: E731
    views = {"window": window, "all": lambda q, m: gallery}

    missing = [str(w) for ws in conditions(args.models).values() for w in ws if w is not None and not w.exists()]
    if missing:
        raise SystemExit("missing models:\n" + "\n".join(missing))

    rank, aur = {}, {}
    for name, ws in conditions(args.models).items():
        rows, a = {}, []
        for w in ws:
            feats, ok = embeddings(passages, args.dir, CROP, "m1", w)
            for view, pick in views.items():
                rows.setdefault((view, False), []).append(ranks(queries, pick, feats, ok, index)[0])
                rows.setdefault((view, True), []).append(time_ranks(queries, pick, feats, ok, index, per_minute)[0])
            best, _, paired = open_set(exits, window, feats, ok, index)
            a.append(auroc(best[paired], best[~paired]))
        for key, r in rows.items():
            rank[(name, *key)] = np.stack(r)
        aur[name] = a

    rng = np.random.default_rng(args.seed)
    js = {"queries": len(queries), "per_minute": per_minute, "results": {}, "gaps": {}}
    lines = [f"# E3: renders + k real pairs, crop {CROP}, {len(queries)} test queries", "",
             "Mean (min-max) over seeds; M1 is one run. 'time': secondary, fixed weight "
             f"{per_minute} per minute from the development set, not a result.", "",
             "| condition | place 1 hour | top 5 hour | place 1 3 days | top 5 3 days | place 1 hour, time | AUROC |",
             "|---|---|---|---|---|---|---|"]
    for name in conditions(args.models):
        cells = []
        for view, timed, top in (("window", False, 1), ("window", False, 5), ("all", False, 1), ("all", False, 5),
                                 ("window", True, 1)):
            per = (rank[name, view, timed] < top).mean(1)
            js["results"][f"{name}/{view}/{'time' if timed else 'look'}/top{top}"] = per.tolist()
            cells.append(f"{per.mean():.3f} ({per.min():.2f}-{per.max():.2f})" if len(per) > 1 else f"{per[0]:.3f}")
        js["results"][f"{name}/auroc"] = aur[name]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {np.mean(aur[name]):.3f} |")
    lines += ["", "## Paired gaps (fixed in the plan), no time", "",
              "| a - b | place 1 hour [95%] | top 5 hour [95%] | place 1 3 days [95%] |", "|---|---|---|---|"]
    for a, b in comparisons():
        cells = []
        for view, top in (("window", 1), ("window", 5), ("all", 1)):
            g, lo, hi = paired_gap((rank[a, view, False] < top).astype(float),
                                   (rank[b, view, False] < top).astype(float), rng)
            js["gaps"][f"{a} - {b}/{view}/top{top}"] = [g, lo, hi]
            cells.append(f"{g:+.3f} [{lo:+.2f}, {hi:+.2f}]{' clear' if lo > 0 or hi < 0 else ''}")
        lines.append(f"| {a} - {b} | " + " | ".join(cells) + " |")
    (args.dir / "eval").mkdir(exist_ok=True)
    (args.dir / "eval" / "real_pairs.md").write_text("\n".join(lines) + "\n")
    (args.dir / "eval" / "real_pairs.json").write_text(json.dumps(js, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
