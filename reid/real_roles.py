"""E5a: renders with a fixed camera role per site against the v1 renders,
scored on real pairs. Crop D, 5 seeds: "renders v1" = reid_v1/m3_D_s*, "renders roles" = reid_v3roles/m3_D_s* (copied to
$WORK_ROOT/models/reid_v3roles/m3roles_D_s* on the Mac, so the feature cache does not mix them up with v1), and M1
(untrained DINOv2) as reference. Main number: place 1 in the hour before, no time; roles - v1 paired over queries
and seeds, 95% bootstrap (2000 rounds, seed 0). Also top 5, place 1 over all days and AUROC for no pair.

    python -m reid.real_roles <dir> --models $WORK_ROOT/models [--errors <dev dir>/eval/errors]

With --errors (development days only): how many of the pairs classified by eye move to place 1, per cause
(descriptive). Writes <dir>/eval/real_roles.md and real_roles.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reid.real_checks import SEEDS, auroc, embeddings, open_set, paired_gap, ranks

CROP = "D"


def conditions(models):
    return {"M1 (no training)": [None],
            "renders v1": [models / "reid_v1" / f"m3_{CROP}_s{s}" / "model.pt" for s in SEEDS],
            "renders roles": [models / "reid_v3roles" / f"m3roles_{CROP}_s{s}" / "model.pt" for s in SEEDS]}


def by_cause(errors_dir, queries, p1_v1, p1_roles):
    """Pairs failing in most seeds (as reid.real_errors, same order as its sheets) per cause by eye: how many are at
    place 1 in most seeds with each model."""
    rows = json.loads((errors_dir / "errors.json").read_text())
    eye = json.loads((errors_dir / "by_eye.json").read_text())["pairs"]
    fails = sorted([r for r in rows if r["place1"] < 0.5], key=lambda r: (r["place1"], -r["mean_rank"]))
    qi = {q["id"]: i for i, (q, _) in enumerate(queries)}
    out = {}
    for k, r in enumerate(fails, 1):
        cause = eye.get(str(k), "unclassified")
        i = qi[r["query"]]
        c = out.setdefault(cause, {"pairs": 0, "v1": 0, "roles": 0})
        c["pairs"] += 1
        c["v1"] += int(p1_v1[i] > 0.5)
        c["roles"] += int(p1_roles[i] > 0.5)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--errors", type=Path, help="development days only: eval/errors with errors.json, by_eye.json")
    ap.add_argument("--max-dwell", type=float, default=60, help="minutes (gallery 'window')")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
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
                rows.setdefault(view, []).append(ranks(queries, pick, feats, ok, index)[0])
            best, _, paired = open_set(exits, window, feats, ok, index)
            a.append(auroc(best[paired], best[~paired]))
        for view, r in rows.items():
            rank[name, view] = np.stack(r)
        aur[name] = a

    rng = np.random.default_rng(args.seed)
    js = {"queries": len(queries), "results": {}, "gaps": {}}
    lines = [f"# E5a: camera roles in the renders, crop {CROP}, {len(queries)} queries ({args.dir})", "",
             "Mean (min-max) over seeds; M1 is one run. No time.", "",
             "| condition | place 1 hour | top 5 hour | place 1 all days | top 5 all days | AUROC |",
             "|---|---|---|---|---|---|"]
    for name in conditions(args.models):
        cells = []
        for view, top in (("window", 1), ("window", 5), ("all", 1), ("all", 5)):
            per = (rank[name, view] < top).mean(1)
            js["results"][f"{name}/{view}/top{top}"] = per.tolist()
            cells.append(f"{per.mean():.3f} ({per.min():.2f}-{per.max():.2f})" if len(per) > 1 else f"{per[0]:.3f}")
        js["results"][f"{name}/auroc"] = aur[name]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {np.mean(aur[name]):.3f} |")
    lines += ["", "## Paired gap (fixed in the plan)", "",
              "| a - b | place 1 hour [95%] | top 5 hour [95%] | place 1 all days [95%] |", "|---|---|---|---|"]
    a, b = "renders roles", "renders v1"
    cells = []
    for view, top in (("window", 1), ("window", 5), ("all", 1)):
        g, lo, hi = paired_gap((rank[a, view] < top).astype(float), (rank[b, view] < top).astype(float), rng)
        js["gaps"][f"{a} - {b}/{view}/top{top}"] = [g, lo, hi]
        cells.append(f"{g:+.3f} [{lo:+.2f}, {hi:+.2f}]{' clear' if lo > 0 or hi < 0 else ''}")
    lines.append(f"| {a} - {b} | " + " | ".join(cells) + " |")

    if args.errors:
        p1 = {n: (rank[n, "window"] == 0).mean(0) for n in ("renders v1", "renders roles")}
        causes = by_cause(args.errors, queries, p1["renders v1"], p1["renders roles"])
        js["by_cause"] = causes
        lines += ["", "## Pairs that failed with v1, by cause by eye (descriptive)", "",
                  "Place 1 in most seeds (> 2 of 5).", "", "| cause | pairs | v1 | roles |", "|---|---|---|---|"]
        for cause, c in sorted(causes.items(), key=lambda kv: -kv[1]["pairs"]):
            lines.append(f"| {cause} | {c['pairs']} | {c['v1']} | {c['roles']} |")
        lost = int(((p1["renders v1"] > 0.5) & (p1["renders roles"] <= 0.5)).sum())
        won = int(((p1["renders v1"] <= 0.5) & (p1["renders roles"] > 0.5)).sum())
        lines += ["", f"All pairs: {won} move to place 1 with roles, {lost} drop from place 1."]
        js["moved"] = {"won": won, "lost": lost}

    (args.dir / "eval").mkdir(exist_ok=True)
    (args.dir / "eval" / "real_roles.md").write_text("\n".join(lines) + "\n")
    (args.dir / "eval" / "real_roles.json").write_text(json.dumps(js, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
