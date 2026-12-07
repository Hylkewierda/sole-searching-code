"""Checks on the result of reid/real_eval.py, on the same crops and labels:

  time     rank the entrance passages newest first, without looking at them
  nearby   only the entrance passages within --nearby minutes of the correct one: same light, same time of day,
           so a model that reads the light instead of the shoe falls to the random score here
  gaps     paired difference between two conditions with a 95% interval: per round one draw of the queries for
           both, and per condition a draw of the seeds (as eval/bootstrap_map.py)
  crowded  the same without passages of more than two shoes
  open     exit passages labelled 'match' against 'none': does the best similarity tell them apart?

    python -m reid.real_checks <dir> --models $WORK_ROOT/models

Embeddings are cached in <dir>/eval/feats. Writes <dir>/eval/checks.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reid.features import Dinov2
from reid.real_eval import features

SEEDS = range(5)
FOLDERS = {"m3": "reid_v1", "m3v2": "reid_v2"}
CONDITIONS = [f"{m}_{c}" for m in ("m0", "m1", "m3", "m3v2") for c in "AD"]
GAPS = [("m3_D", "m1_D"), ("m3_A", "m1_A"), ("m3_D", "m3_A"), ("m3v2_D", "m3v2_A"), ("m3_D", "m3v2_D"),
        ("m3_A", "m3v2_A"), ("m3_D", "time"), ("m3_D", "random")]


def rank_of(ids, match, scores):
    """Rank of the first correct passage with ids sorted on score, high first, and the number of candidates (a
    walker cut into pieces counts once). None when no correct passage is among them."""
    hit = np.array([i in match for i in ids], dtype=bool)
    if not hit.any():
        return None
    return int(np.nonzero(hit[np.argsort(-np.asarray(scores), kind="stable")])[0][0]), len(ids) - int(hit.sum()) + 1


def nearby(query, match, gallery, minutes):
    """Entrance passages within this many minutes of the correct ones, none after the exit."""
    times = [p["t0"] for p in gallery if p["id"] in match]
    return [p for p in gallery if min(times) - 60 * minutes <= p["t0"] <= max(times) + 60 * minutes
            and p["t1"] <= query["t0"]]


def paired_gap(a, b, rng, rounds=2000):
    """Mean of a minus mean of b with a 95% interval. a, b: per-query values, shape (runs, queries)."""
    gaps = []
    for _ in range(rounds):
        q = rng.integers(0, a.shape[1], a.shape[1])
        gaps.append(a[rng.integers(0, len(a), len(a))][:, q].mean() - b[rng.integers(0, len(b), len(b))][:, q].mean())
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def auroc(pos, neg):
    """Chance that a random pos scores above a random neg."""
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def precision_at(best, correct, share):
    """Share of correct answers among the most confident share of the passages."""
    keep = np.argsort(-best, kind="stable")[:max(1, round(share * len(best)))]
    return float(correct[keep].mean())


def weights_of(models, name, crop):
    return [models / FOLDERS[name] / f"{name}_{crop}_s{s}" / "model.pt" for s in SEEDS] if name in FOLDERS else [None]


def embeddings(passages, root, crop, name, weights):
    """Passage vectors of one run, from the cache when they are there."""
    cache = root / "eval" / "feats"
    cache.mkdir(exist_ok=True)
    file = cache / f"{weights.parent.name if weights else name + '_' + crop}.npz"
    if file.exists():
        d = np.load(file)
        return d["feats"], d["ok"]
    feats, ok = features(passages, root, crop, "m0" if name == "m0" else "m1",
                         None if name == "m0" else Dinov2(weights=weights))
    np.savez(file, feats=feats, ok=ok)
    return feats, ok


def ranks(queries, pick, feats, ok, index):
    """(rank, candidates) per query, as two arrays."""
    rows = []
    for q, match in queries:
        ids = [p["id"] for p in pick(q, match) if ok[index[p["id"]]]]
        rows.append(rank_of(ids, match, feats[[index[i] for i in ids]] @ feats[index[q["id"]]]))
    return np.array(rows).T


def open_set(exits, pick, feats, ok, index):
    """Best similarity per exit passage, whether that answer is correct, and whether a pair exists."""
    out = []
    for q, match in exits:
        ids = [p["id"] for p in pick(q, match) if ok[index[p["id"]]]]
        if ids:
            sims = feats[[index[i] for i in ids]] @ feats[index[q["id"]]]
            out.append((sims.max(), ids[int(sims.argmax())] in match, bool(match)))
    best, correct, paired = map(np.array, zip(*out))
    return best, correct.astype(bool), paired.astype(bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--max-dwell", type=float, default=60, help="minutes (gallery 'window')")
    ap.add_argument("--nearby", type=float, default=10, help="minutes around the correct passage")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    passages = json.loads((args.dir / "passages.json").read_text())
    labels = json.loads((args.dir / "matches.json").read_text())
    index = {p["id"]: i for i, p in enumerate(passages)}
    out_ = [p for p in passages if p["camera"] == "out"]
    gallery = [p for p in passages if p["camera"] == "in"]
    label = lambda p: labels.get(p["id"], {}).get("label")   # noqa: E731
    queries = [(p, set(labels[p["id"]]["match"])) for p in out_ if label(p) == "match"]
    exits = queries + [(p, set()) for p in out_ if label(p) == "none"]

    def window(g):
        return lambda q, m: [p for p in g if p["t1"] <= q["t0"] and p["t0"] >= q["t0"] - 60 * args.max_dwell]

    calm = [p for p in gallery if p["max_shoes"] <= 2]
    calm_queries = [(q, m & {p["id"] for p in calm}) for q, m in queries if q["max_shoes"] <= 2]
    calm_queries = [(q, m) for q, m in calm_queries if m]
    views = {"window": (queries, window(gallery)), "all": (queries, lambda q, m: gallery),
             "nearby": (queries, lambda q, m: nearby(q, m, gallery, args.nearby)),
             "window, no crowded": (calm_queries, window(calm))}

    rank, cands, opens = {}, {}, {}
    for cond in CONDITIONS:
        name, crop = cond.split("_")
        for w in weights_of(args.models, name, crop):
            feats, ok = embeddings(passages, args.dir, crop, name, w)
            for view, (qs, pick) in views.items():
                r, n = ranks(qs, pick, feats, ok, index)
                rank.setdefault((view, cond), []).append(r)
                cands[view] = n
            if name in FOLDERS:
                opens.setdefault(cond, []).append(open_set(exits, window(gallery), feats, ok, index))
    rank = {k: np.stack(v) for k, v in rank.items()}
    newest = [rank_of([p["id"] for p in c], m, [p["t0"] for p in c]) for q, m in queries
              for c in [window(gallery)(q, m)]]
    rank["window", "time"] = np.array([[r for r, _ in newest]])

    rng = np.random.default_rng(args.seed)
    keep = {v: cands[v] >= (2 if v == "nearby" else 1) for v in views}
    lines = [f"# Checks on the real result: {len(queries)} queries, {len(exits)} exit passages with a label", "",
             "Mean over seeds. nearby: only queries with a wrong candidate within the time range.", "",
             "| view | condition | queries | median candidates | rank-1 | rank-5 | random rank-1 | random rank-5 |",
             "|---|---|---|---|---|---|---|---|"]
    for view in views:
        n = cands[view][keep[view]]
        for cond in [c for c in CONDITIONS + ["time"] if (view, c) in rank]:
            r = rank[view, cond][:, keep[view]]
            lines.append(f"| {view} | {cond} | {len(n)} | {np.median(n):.0f} | {(r == 0).mean():.3f} | "
                         f"{(r < 5).mean():.3f} | {(1 / n).mean():.3f} | {np.minimum(5 / n, 1).mean():.3f} |")
    lines += ["", "## Paired gaps", "", "| view | a - b | rank-1 [95%] | rank-5 [95%] |", "|---|---|---|---|"]
    for view in views:
        n = cands[view][keep[view]]
        for a, b in GAPS:
            if (view, b) not in rank and b != "random":
                continue
            cells = []
            for top, chance in ((1, 1 / n), (5, np.minimum(5 / n, 1))):
                va = (rank[view, a][:, keep[view]] < top).astype(float)
                vb = chance[None, :] if b == "random" else (rank[view, b][:, keep[view]] < top).astype(float)
                g, lo, hi = paired_gap(va, vb, rng)
                cells.append(f"{g:+.3f} [{lo:+.2f}, {hi:+.2f}]{' clear' if lo > 0 or hi < 0 else ''}")
            lines.append(f"| {view} | {a} - {b} | {cells[0]} | {cells[1]} |")
    lines += ["", "## Exit passages with and without a pair (window)", "",
              "AUROC: best similarity of 'match' against 'none'. Precision: correct answers among the most confident "
              "passages, over all exit passages labelled 'match' or 'none'. Mean over seeds.", "",
              "| condition | AUROC | precision top 10% | top 20% | top 30% |", "|---|---|---|---|---|"]
    for cond, runs in opens.items():
        a = np.mean([auroc(b[p], b[~p]) for b, _, p in runs])
        ps = [np.mean([precision_at(b, c, s) for b, c, _ in runs]) for s in (0.1, 0.2, 0.3)]
        lines.append(f"| {cond} | {a:.3f} | {ps[0]:.3f} | {ps[1]:.3f} | {ps[2]:.3f} |")
    (args.dir / "eval" / "checks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
