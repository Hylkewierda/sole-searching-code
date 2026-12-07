"""Time weighed in as a dwell-time curve instead of a straight line (follow-up of reid/real_time.py).

The straight line (score = similarity - w * minutes) always prefers the most recent entrance passage, also one of 20
seconds ago, while hardly anyone leaves the store that fast. Here the time term has a sweet spot:

    score = similarity + lam * log p(minutes)

with p a log-normal fitted on the dwell times (exit start minus entrance start) of the hand-matched pairs of the
development set. An entrance passage that ends after the exit starts still gets no chance.

  choose  without --dwell-from: fit the log-normal on this set's pairs, try every lam of GRID per crop and keep the
          one with the highest place 1 in the hour before (mean over 5 seeds), a tie to the smaller lam. Writes
          <dir>/eval/dwell_weight.json and dwell_weight.md.
  fixed   with --dwell-from <dev>/eval/dwell_weight.json and --per-minute-from <dev>/eval/time_weight.json: score
          this set with the dev curve and lam, next to the straight line chosen there. Writes <dir>/eval/dwell.md
          and dwell.json.

Caveat: the development pairs were matched with the time visible, so their dwell times can lean on time a little;
the test pairs were matched blind and are only used to measure.

    python -m reid.real_dwell <dev dir> --models $WORK_ROOT/models
    python -m reid.real_dwell <test dir> --models $WORK_ROOT/models --dwell-from <dev>/eval/dwell_weight.json \
        --per-minute-from <dev>/eval/time_weight.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reid.real_checks import embeddings, paired_gap, rank_of, ranks, weights_of
from reid.real_time import best_weight, spread, time_ranks

GRID = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5)


def dwell_minutes(queries):
    """Minutes from the matched entrance passage to the exit passage, one per query."""
    return np.array([(q["t0"] - m["t0"]) / 60 for q, m in queries], dtype=float)


def fit_lognormal(minutes):
    logs = np.log(minutes)
    return float(logs.mean()), float(logs.std(ddof=1))


def log_p(minutes, mu, sigma):
    """Log density of the log-normal; -inf at or below zero minutes."""
    m = np.asarray(minutes, dtype=float)
    out = np.full(m.shape, -np.inf)
    pos = m > 0
    lm = np.log(m[pos])
    out[pos] = -lm - np.log(sigma * np.sqrt(2 * np.pi)) - (lm - mu) ** 2 / (2 * sigma ** 2)
    return out


def with_dwell(sims, query, cands, lam, mu, sigma):
    minutes = np.array([(query["t0"] - p["t0"]) / 60 for p in cands], dtype=float)
    after = np.array([p["t1"] > query["t0"] for p in cands], dtype=bool)
    score = np.asarray(sims, dtype=float) + (lam * log_p(minutes, mu, sigma) if lam else 0.0)
    return np.where(after, -np.inf, score)


def dwell_ranks(queries, pick, feats, ok, index, lam, mu, sigma, time_only=False):
    rows = []
    for q, match in queries:
        cands = [p for p in pick(q, match) if ok[index[p["id"]]]]
        sims = feats[[index[p["id"]] for p in cands]] @ feats[index[q["id"]]]
        if time_only:
            sims = np.zeros(len(cands))
        rows.append(rank_of([p["id"] for p in cands], match, with_dwell(sims, q, cands, lam, mu, sigma)))
    return np.array(rows).T


def choose(queries, views, feats, index, pairs, args):
    mu, sigma = fit_lognormal(dwell_minutes(pairs))
    table, chosen = {}, {}
    for crop in "DA":
        for lam in GRID:
            for view, pick in views.items():
                table[crop, lam, view] = np.stack([dwell_ranks(queries, pick, f, ok, index, lam, mu, sigma)[0]
                                                   for f, ok in feats[crop]])
        chosen[crop] = best_weight({lam: float((table[crop, lam, "window"] == 0).mean()) for lam in GRID})
    peak = float(np.exp(mu - sigma ** 2))
    lines = [f"# Dwell-time curve, chosen on {args.dir}: {len(queries)} queries, M3 on all 60 sites, 5 seeds", "",
             f"Log-normal on the {len(pairs)} hand-matched pairs: median of the fit {np.exp(mu):.1f} min (data {np.median(dwell_minutes(pairs)):.1f}), peak {peak:.1f} min "
             f"(mu {mu:.3f}, sigma {sigma:.3f}). score = similarity + lam * log p(minutes). Chosen per crop: highest "
             "place 1 in the hour before (mean over seeds), a tie to the smaller lam. Mean (min-max) over seeds.", "",
             f"Chosen: D lam = {chosen['D']}, A lam = {chosen['A']}.", "",
             "| crop | lam | hour before, place 1 | top 5 | 3 days, place 1 | top 5 |", "|---|---|---|---|---|---|"]
    for crop in "DA":
        for lam in GRID:
            cells = [spread(table[crop, lam, view], top)[1] for view in views for top in (1, 5)]
            mark = " chosen" if lam == chosen[crop] else ""
            lines.append(f"| {crop} | {lam}{mark} | " + " | ".join(cells) + " |")
    out = {"lam": chosen, "mu": mu, "sigma": sigma, "chosen_on": str(args.dir), "queries": len(queries),
           "criterion": "highest mean place 1 in the hour before over 5 seeds of M3 (60 sites); tie to the smaller lam"}
    (args.dir / "eval" / "dwell_weight.json").write_text(json.dumps(out, indent=1))
    (args.dir / "eval" / "dwell_weight.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def fixed(queries, views, feats, index, pairs, args):
    src = json.loads(args.dwell_from.read_text())
    lin = json.loads(args.per_minute_from.read_text())["per_minute"]
    mu, sigma, lam = src["mu"], src["sigma"], src["lam"]
    rank = {}
    for view, pick in views.items():
        f0, ok0 = feats["D"][0]
        rank[view, "time line"] = time_ranks(queries, pick, np.zeros_like(f0), ok0, index, 1.0)[0][None]
        rank[view, "time curve"] = dwell_ranks(queries, pick, f0, ok0, index, 1.0, mu, sigma, time_only=True)[0][None]
        for crop in "DA":
            rank[view, f"m3_{crop}"] = np.stack([ranks(queries, pick, f, ok, index)[0] for f, ok in feats[crop]])
            rank[view, f"m3_{crop}+line"] = np.stack([time_ranks(queries, pick, f, ok, index, lin[crop])[0]
                                                      for f, ok in feats[crop]])
            for tag, k in (("+curve", 1.0), ("+curve/2", 0.5), ("+curve*2", 2.0)):
                rank[view, f"m3_{crop}{tag}"] = np.stack([dwell_ranks(queries, pick, f, ok, index, k * lam[crop],
                                                                      mu, sigma)[0] for f, ok in feats[crop]])
    test_mu, test_sigma = fit_lognormal(dwell_minutes(pairs))
    lines = [f"# Dwell-time curve against the straight line: {len(queries)} queries, both fixed on {src['chosen_on']}",
             "", f"Curve: log-normal mu {mu:.3f}, sigma {sigma:.3f} (median {np.exp(mu):.1f} min); on this set's own "
             f"pairs it would be median {np.exp(test_mu):.1f} min, sigma {test_sigma:.3f} (shown only, not used). "
             f"lam D {lam['D']}, A {lam['A']}; line w D {lin['D']}, A {lin['A']} per minute. /2 and *2 are checks on "
             "lam. Mean (min-max) over seeds.", "", "| view | condition | place 1 | top 5 |", "|---|---|---|---|"]
    out = {"lam": lam, "mu": mu, "sigma": sigma, "per_minute": lin, "queries": len(queries)}
    names = ["time line", "time curve"] + [f"m3_{c}{t}" for c in "DA"
                                           for t in ("", "+line", "+curve", "+curve/2", "+curve*2")]
    for view in views:
        for name in names:
            cells = []
            for top in (1, 5):
                per, cell = spread(rank[view, name], top)
                out[f"{view}/{name}/top{top}"] = per.tolist()
                cells.append(cell)
            lines.append(f"| {view} | {name} | {cells[0]} | {cells[1]} |")
    gaps = [("m3_D+curve", "m3_D+line"), ("m3_A+curve", "m3_A+line"), ("m3_D+curve", "m3_D"),
            ("m3_A+curve", "m3_A"), ("time curve", "time line")]
    rng = np.random.default_rng(args.seed)
    lines += ["", "## Paired gaps", "", "| view | a - b | place 1 [95%] | top 5 [95%] |", "|---|---|---|---|"]
    for view in views:
        for a, b in gaps:
            cells = []
            for top in (1, 5):
                g, lo, hi = paired_gap((rank[view, a] < top).astype(float), (rank[view, b] < top).astype(float), rng)
                out[f"gap/{view}/{a}-{b}/top{top}"] = [g, lo, hi]
                cells.append(f"{g:+.3f} [{lo:+.2f}, {hi:+.2f}]{' clear' if lo > 0 or hi < 0 else ''}")
            lines.append(f"| {view} | {a} - {b} | {cells[0]} | {cells[1]} |")
    (args.dir / "eval" / "dwell.md").write_text("\n".join(lines) + "\n")
    (args.dir / "eval" / "dwell.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--dwell-from", type=Path, help="dwell_weight.json of the development set")
    ap.add_argument("--per-minute-from", type=Path, help="time_weight.json of the development set (straight line)")
    ap.add_argument("--max-dwell", type=float, default=60, help="minutes (view 'window')")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    passages = json.loads((args.dir / "passages.json").read_text())
    labels = json.loads((args.dir / "matches.json").read_text())
    index = {p["id"]: i for i, p in enumerate(passages)}
    byid = {p["id"]: p for p in passages}
    gallery = [p for p in passages if p["camera"] == "in"]
    queries = [(p, set(labels[p["id"]]["match"])) for p in passages if p["camera"] == "out"
               and labels.get(p["id"], {}).get("label") == "match"]
    # dwell time from the entrance passage matched first; a walker split over several entrance passages counts once
    pairs = [(p, byid[labels[p["id"]]["match"][0]]) for p, _ in queries if labels[p["id"]]["match"][0] in byid]
    views = {"window": lambda q, m: [p for p in gallery if p["t1"] <= q["t0"] and p["t0"] >= q["t0"] - 60 * args.max_dwell],
             "all": lambda q, m: gallery}
    (args.dir / "eval").mkdir(exist_ok=True)
    feats = {crop: [embeddings(passages, args.dir, crop, "m3", w) for w in weights_of(args.models, "m3", crop)]
             for crop in "DA"}
    (fixed if args.dwell_from else choose)(queries, views, feats, index, pairs, args)


if __name__ == "__main__":
    main()
