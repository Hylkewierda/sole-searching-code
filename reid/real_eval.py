"""Score a re-identification method on real passages (reid/clips.py) against the hand labels of
reid/match_tool.py: every exit passage labelled 'match' is a query, ranked against the entrance passages.

  window  entrance passages of the --max-dwell minutes before the query (what a store could use)
  all     every entrance passage of the recording (harder: more candidates)

Features as on the renders (reid/features.py), but from the stored crops: M0 colour histogram, M1 DINOv2,
M3 = M1 with --weights. One vector per passage, the mean over its crops. [95%]: bootstrap over queries.

    python -m reid.real_eval <dir> --method m1 --weights <m3_D.pt> --crops A D --name m3_D_s0
    python -m reid.collect <dir>/eval > <dir>/eval/summary.md

Writes <dir>/eval/results_<name>.json (same layout as reid/evaluate.py) and report_<name>.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from reid.features import Dinov2, hsv_hist


def features(passages, root, crop, method, embedder):
    vecs, ok = [], []
    for p in passages:
        crops = [Image.open(root / "crops" / s).convert("RGB") for s in p["crops"][crop]]
        if not crops:
            vecs.append(None)
            ok.append(False)
            continue
        f = np.stack([hsv_hist(c) for c in crops]) if method == "m0" else embedder(crops)
        v = f.mean(0)
        vecs.append(v / max(np.linalg.norm(v), 1e-8))
        ok.append(True)
    dim = next(v.shape[0] for v in vecs if v is not None)
    return np.stack([v if v is not None else np.zeros(dim, np.float32) for v in vecs]), np.array(ok)


def score(queries, gallery, feats, ok, index, max_dwell, min_dwell, pooled):
    """Per query: rank of its first correct entrance passage (a walker cut into pieces has several), the
    average precision over its correct passages, and the number of candidates."""
    rows = []
    for q, match in queries:
        if not ok[index[q["id"]]]:
            continue
        g = [p for p in gallery if ok[index[p["id"]]] and
             (pooled or (p["t1"] <= q["t0"] - min_dwell and p["t0"] >= q["t0"] - 60 * max_dwell))]
        ids = [p["id"] for p in g]
        hit = np.array([i in match for i in ids])
        if not hit.any():
            continue
        sims = feats[[index[i] for i in ids]] @ feats[index[q["id"]]]
        order = np.argsort(-sims, kind="stable")
        pos = np.nonzero(hit[order])[0]
        rows.append({"query": q["id"], "rank": int(pos[0]), "ap": float(np.mean([(k + 1) / (r + 1) for k, r in
                                                                             enumerate(pos)])),
                     "n_gallery": len(ids) - int(hit.sum()) + 1})
    return rows


def summarize(rows, rng, rounds=2000):
    r = np.array([x["rank"] for x in rows])
    vals = {"rank-1": (r == 0).astype(float), "rank-5": (r < 5).astype(float), "mAP": np.array([x["ap"] for x in rows])}
    out = {}
    for k, v in vals.items():
        boot = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(rounds)] if len(v) else [np.nan]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        out[k] = {"value": float(v.mean()) if len(v) else float("nan"), "ci": [float(lo), float(hi)],
                  "n_queries": int(len(v))}
    out["random rank-1"] = float(np.mean([1 / x["n_gallery"] for x in rows])) if rows else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--method", choices=["m0", "m1"], required=True)
    ap.add_argument("--weights", type=Path, help="fine-tuned DINOv2 state dict (M3); --method m1")
    ap.add_argument("--crops", nargs="+", default=["A", "D"], choices=["A", "D"])
    ap.add_argument("--name")
    ap.add_argument("--max-dwell", type=float, default=60, help="minutes (gallery 'window')")
    ap.add_argument("--min-dwell", type=float, default=0, help="seconds (gallery 'window')")
    ap.add_argument("--skip-crowded", action="store_true", help="leave out passages with more than two shoes")
    ap.add_argument("--entrance", default="in")
    ap.add_argument("--exit", default="out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    passages = json.loads((args.dir / "passages.json").read_text())
    labels = json.loads((args.dir / "matches.json").read_text())
    if args.skip_crowded:
        passages = [p for p in passages if p["max_shoes"] <= 2]
    index = {p["id"]: i for i, p in enumerate(passages)}
    gallery = [p for p in passages if p["camera"] == args.entrance]
    queries = [(p, set(labels[p["id"]]["match"])) for p in passages if p["camera"] == args.exit
               and labels.get(p["id"], {}).get("label") == "match"]
    embedder = Dinov2(weights=args.weights) if args.method == "m1" else None
    name = args.name or args.method
    out = args.dir / "eval"
    out.mkdir(exist_ok=True)
    counts = {k: sum(1 for v in labels.values() if v["label"] == k) for k in ("match", "none", "unsure", "junk")}
    lines = [f"# Re-identification on real passages: {name}", "",
             f"{len(gallery)} entrance passages, {sum(p['camera'] == args.exit for p in passages)} exit passages; "
             f"labels: {counts}. Queries: exit passages labelled 'match'. [95%]: bootstrap over queries.", "",
             "| crop | gallery | queries | rank-1 | rank-5 | mAP | random rank-1 |", "|---|---|---|---|---|---|---|"]
    results = {}
    for crop in args.crops:
        feats, ok = features(passages, args.dir, crop, args.method, embedder)
        for gal, pooled in (("window", False), ("all", True)):
            rows = score(queries, gallery, feats, ok, index, args.max_dwell, args.min_dwell, pooled)
            res = summarize(rows, np.random.default_rng(args.seed))
            results[f"{crop}/{gal}"] = res
            f = lambda k: f"{res[k]['value']:.3f} [{res[k]['ci'][0]:.2f}, {res[k]['ci'][1]:.2f}]"  # noqa: E731
            lines.append(f"| {crop} | {gal} | {res['rank-1']['n_queries']} | {f('rank-1')} | {f('rank-5')} | "
                         f"{f('mAP')} | {res['random rank-1']:.3f} |")
    (out / f"results_{name}.json").write_text(json.dumps(results, indent=1))
    (out / f"report_{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
