"""Time between entrance and exit weighed into the similarity of M3 (all 60 rendered sites) on the real pairs:
score = similarity - w * minutes since the entrance passage, and an entrance passage after the exit gets no chance.
Someone who passed the entrance 5 minutes ago is a likelier match than someone of 50 minutes ago.

  choose  without --per-minute-from: try every w of GRID per crop on this set and keep the one with the highest
          place 1 in the hour before, mean over the 5 seeds; a tie goes to the smaller w. Only on the development
          set (3-5 Nov). Writes <dir>/eval/time_weight.json and time_weight.md.
  fixed   with --per-minute-from <dev>/eval/time_weight.json: score this set with the weights chosen there, and with
          half and double of them as a check on that choice. Writes <dir>/eval/time.md and time.json.

Conditions: time only (newest first), M3 without time (as reid/real_checks.py), M3 with time. View "all" without
time keeps the entrance passages after the exit, as in reid/real_eval.py; with time they drop out. Gaps are paired
over queries and seeds, as in reid/real_checks.py.

    python -m reid.real_time <dev dir> --models $WORK_ROOT/models
    python -m reid.real_time <test dir> --models $WORK_ROOT/models --per-minute-from <dev dir>/eval/time_weight.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reid.real_checks import embeddings, paired_gap, rank_of, ranks, weights_of

GRID = (0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
CHECKS = (("+time", 1.0), ("+time/2", 0.5), ("+time*2", 2.0))
GAPS = (("m3_D+time", "m3_D"), ("m3_A+time", "m3_A"), ("m3_D+time", "time"), ("m3_A+time", "time"),
        ("m3_D+time", "m3_A+time"), ("m3_D", "time"))


def with_time(sims, query, cands, per_minute):
    """Similarity minus per_minute for every minute between the entrance passage and the exit; an entrance passage
    that ends after the exit starts can't be the same walker."""
    minutes = np.array([(query["t0"] - p["t0"]) / 60 for p in cands], dtype=float)
    after = np.array([p["t1"] > query["t0"] for p in cands], dtype=bool)
    return np.where(after, -np.inf, np.asarray(sims, dtype=float) - per_minute * minutes)


def time_ranks(queries, pick, feats, ok, index, per_minute):
    """(rank, candidates) per query with time weighed in, as two arrays (reid/real_checks.py ranks without it)."""
    rows = []
    for q, match in queries:
        cands = [p for p in pick(q, match) if ok[index[p["id"]]]]
        sims = feats[[index[p["id"]] for p in cands]] @ feats[index[q["id"]]]
        rows.append(rank_of([p["id"] for p in cands], match, with_time(sims, q, cands, per_minute)))
    return np.array(rows).T


def best_weight(place1):
    """The weight with the highest place 1; on a tie the smaller one."""
    return max(sorted(place1), key=lambda w: place1[w])


def spread(r, top):
    per = (r < top).astype(float).mean(1)
    return per, f"{per.mean():.3f} ({per.min():.2f}-{per.max():.2f})"


def choose(queries, views, feats, index, args):
    table, chosen = {}, {}
    for crop in "DA":
        for w in GRID:
            for view, pick in views.items():
                table[crop, w, view] = np.stack([time_ranks(queries, pick, f, ok, index, w)[0] for f, ok in feats[crop]])
        chosen[crop] = best_weight({w: float((table[crop, w, "window"] == 0).mean()) for w in GRID})
    lines = [f"# Weight of time, chosen on {args.dir}: {len(queries)} queries, M3 on all 60 sites, 5 seeds", "",
             "score = similarity - w * minutes since the entrance passage. Chosen per crop: highest place 1 in the "
             "hour before (mean over seeds), a tie to the smaller w. Mean (min-max) over seeds.", "",
             f"Chosen: D w = {chosen['D']}, A w = {chosen['A']}.", "",
             "| crop | w | hour before, place 1 | top 5 | 3 days, place 1 | top 5 |", "|---|---|---|---|---|---|"]
    grid = {}
    for crop in "DA":
        for w in GRID:
            cells = []
            for view in views:
                for top in (1, 5):
                    per, cell = spread(table[crop, w, view], top)
                    grid[f"{crop}/{w}/{view}/top{top}"] = per.tolist()
                    cells.append(cell)
            mark = " chosen" if w == chosen[crop] else ""
            lines.append(f"| {crop} | {w}{mark} | " + " | ".join(cells) + " |")
    out = {"per_minute": chosen, "chosen_on": str(args.dir), "queries": len(queries),
           "criterion": "highest mean place 1 in the hour before over 5 seeds of M3 (60 sites); tie to the smaller w",
           "grid": grid}
    (args.dir / "eval" / "time_weight.json").write_text(json.dumps(out, indent=1))
    (args.dir / "eval" / "time_weight.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def fixed(queries, views, feats, index, args):
    source = json.loads(args.per_minute_from.read_text())
    chosen = source["per_minute"]
    rank, cands = {}, {}
    for crop in "DA":
        for view, pick in views.items():
            rank[view, f"m3_{crop}"] = np.stack([ranks(queries, pick, f, ok, index)[0] for f, ok in feats[crop]])
            for tag, k in CHECKS:
                rank[view, f"m3_{crop}{tag}"] = np.stack([time_ranks(queries, pick, f, ok, index, k * chosen[crop])[0]
                                                          for f, ok in feats[crop]])
    for view, pick in views.items():
        f, ok = feats["D"][0]
        r, n = time_ranks(queries, pick, np.zeros_like(f), ok, index, 1.0)
        rank[view, "time"], cands[view] = r[None], n
    rng = np.random.default_rng(args.seed)
    lines = [f"# Time weighed in: {len(queries)} queries, weights fixed on {source['chosen_on']}", "",
             f"D w = {chosen['D']}, A w = {chosen['A']} per minute; /2 and *2 are checks on that choice, not the "
             f"result. Median candidates: hour before {np.median(cands['window']):.0f}, 3 days "
             f"{np.median(cands['all']):.0f}. Mean (min-max) over seeds.", "",
             "| view | condition | place 1 | top 5 |", "|---|---|---|---|"]
    out = {"per_minute": chosen, "chosen_on": source["chosen_on"], "queries": len(queries)}
    names = ["time"] + [f"m3_{c}{t}" for c in "DA" for t in ("", *[t for t, _ in CHECKS])]
    for view in views:
        for name in names:
            cells = []
            for top in (1, 5):
                per, cell = spread(rank[view, name], top)
                out[f"{view}/{name}/top{top}"] = per.tolist()
                cells.append(cell)
            lines.append(f"| {view} | {name} | {cells[0]} | {cells[1]} |")
    lines += ["", "## Paired gaps", "", "| view | a - b | place 1 [95%] | top 5 [95%] |", "|---|---|---|---|"]
    for view in views:
        for a, b in GAPS:
            cells = []
            for top in (1, 5):
                g, lo, hi = paired_gap((rank[view, a] < top).astype(float), (rank[view, b] < top).astype(float), rng)
                out[f"gap/{view}/{a}-{b}/top{top}"] = [g, lo, hi]
                cells.append(f"{g:+.3f} [{lo:+.2f}, {hi:+.2f}]{' clear' if lo > 0 or hi < 0 else ''}")
            lines.append(f"| {view} | {a} - {b} | {cells[0]} | {cells[1]} |")
    (args.dir / "eval" / "time.md").write_text("\n".join(lines) + "\n")
    (args.dir / "eval" / "time.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--per-minute-from", type=Path, help="time_weight.json of the development set; without it the "
                                                         "weight is chosen on this set")
    ap.add_argument("--max-dwell", type=float, default=60, help="minutes (view 'window')")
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
    (args.dir / "eval").mkdir(exist_ok=True)
    feats = {crop: [embeddings(passages, args.dir, crop, "m3", w) for w in weights_of(args.models, "m3", crop)]
             for crop in "DA"}
    (fixed if args.per_minute_from else choose)(queries, views, feats, index, args)


if __name__ == "__main__":
    main()
