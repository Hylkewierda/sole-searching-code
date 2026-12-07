"""Re-identification evaluation on rendered sites: queries are the passages at camera B, the gallery the
passages at camera A. Two gallery settings:

  site    only the camera-A passages of the query's own site (one shop, a handful of candidates)
  pooled  the camera-A passages of every site in the split (a busy time window, hundreds of candidates)

Per query the gallery is ranked by cosine similarity; a gallery passage is correct when it has the query's
identity. Reported: rank-1, rank-5, mAP, and rank-1 on the hard queries, where another identity of the same
site wears the same shoe (model and colour), or is the same person in other shoes, and for v2 renders where it
wears the same model in another colour, or the same shoe and clothes on another body (only the legs differ), or
the same shoe on the same body in other clothes (only the clothes differ). Plus where wrong top-1 matches land
(same shoe, same model in another colour, same person, other). 95% intervals: 2000 bootstrap draws of query
identities.

    python -m reid.evaluate <renders>/reid_v1_test --method m1 --crops A D --out <dir>
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reid.data import load_renders
from reid.features import Dinov2, passage_features


HARD = (("rank-1 same shoe in site", "same_shoe_other"),
        ("rank-1 same person in site", "same_person_other"),
        ("rank-1 same model other colour in site", "same_shape_other"),
        ("rank-1 only legs differ in site", "legs_differ_other"),
        ("rank-1 only clothes differ in site", "clothes_differ_other"))
WRONG = ("same shoe model", "same model other colour", "same person", "other")


def hard_flags(q, others):
    """others: (model, variant, outfit, body) of the other identities of the query's site."""
    shoe = lambda m, v: m == q["model"] and v == q["variant"]  # noqa: E731
    return {"same_shoe_other": any(shoe(m, v) for m, v, _, _ in others),
            "same_person_other": any(o == q["outfit"] and b == q["body"] for _, _, o, b in others),
            "same_shape_other": any(m == q["model"] and v != q["variant"] for m, v, _, _ in others),
            "legs_differ_other": any(shoe(m, v) and o == q["outfit"] and b != q["body"] for m, v, o, b in others),
            "clothes_differ_other": any(shoe(m, v) and b == q["body"] and o != q["outfit"]
                                        for m, v, o, b in others)}


def rank_queries(passages, feats, ok, pooled):
    """Per query: identity uid, hard flags, ranked gallery list of (uid, model, variant, person, site)."""
    gal = [i for i, p in enumerate(passages) if p["camera"] == "A" and ok[i]]
    out = []
    for qi, q in enumerate(passages):
        if q["camera"] != "B" or not ok[qi]:
            continue
        g = gal if pooled else [i for i in gal if passages[i]["site"] == q["site"]]
        if not any(passages[i]["uid"] == q["uid"] for i in g):
            continue
        sims = feats[g] @ feats[qi]
        order = [g[i] for i in np.argsort(-sims, kind="stable")]
        others = {(p["model"], p["variant"], p["outfit"], p["body"]) for p in passages
                  if p["site"] == q["site"] and p["uid"] != q["uid"]}
        out.append({"uid": q["uid"], **hard_flags(q, others),
                    "ranked": [(passages[i]["uid"], passages[i]["model"], passages[i]["variant"],
                                passages[i]["person"], passages[i]["site"]) for i in order],
                    "q": (q["model"], q["variant"], q["person"], q["site"])})
    return out


def query_scores(r):
    hits = np.array([u == r["uid"] for u, *_ in r["ranked"]])
    pos = np.nonzero(hits)[0]
    ap = np.mean([(k + 1) / (p + 1) for k, p in enumerate(pos)])
    top = r["ranked"][0]
    wrong = None
    if not hits[0]:
        same_site = top[4] == r["q"][3]
        wrong = ("same shoe model" if top[1:3] == r["q"][:2] else
                 "same model other colour" if top[1] == r["q"][0] else
                 "same person" if same_site and top[3] == r["q"][2] else "other")
    return {"r1": float(hits[0]), "r5": float(hits[:5].any()), "ap": float(ap), "wrong": wrong}


def summarize(results, rng, rounds=2000):
    uids = sorted({r["uid"] for r in results})
    by = {u: [i for i, r in enumerate(results) if r["uid"] == u] for u in uids}
    s = [query_scores(r) for r in results]

    def stat(idx, key, sub=None):
        vals = [s[i][key] for i in idx if sub is None or results[i][sub]]
        return float(np.mean(vals)) if vals else float("nan")

    out = {}
    for name, key, sub in (("rank-1", "r1", None), ("rank-5", "r5", None), ("mAP", "ap", None),
                           *((n, "r1", flag) for n, flag in HARD)):
        point = stat(range(len(results)), key, sub)
        boot = []
        for _ in range(rounds):
            idx = [i for u in rng.choice(uids, len(uids)) for i in by[u]]
            boot.append(stat(idx, key, sub))
        boot = np.array(boot)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any() else (np.nan, np.nan)
        n = sum(1 for r in results if sub is None or r[sub])
        out[name] = {"value": point, "ci": [float(lo), float(hi)], "n_queries": n}
    wrong = [x["wrong"] for x in s if x["wrong"]]
    out["wrong top-1"] = {k: wrong.count(k) for k in WRONG}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("renders", type=Path)
    ap.add_argument("--method", choices=["m0", "m1"], required=True)
    ap.add_argument("--weights", type=Path, help="fine-tuned DINOv2 state dict (M3); --method m1")
    ap.add_argument("--crops", nargs="+", default=["A", "D"], choices=["A", "B", "C", "D"])
    ap.add_argument("--name", help="condition name in the report (default: the method)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    passages = load_renders(args.renders)
    embedder = Dinov2(weights=args.weights) if args.method == "m1" else None
    name = args.name or args.method
    lines = [f"# Re-identification: {name} on {args.renders.name}", "",
             f"{len(passages)} passages, {len({p['uid'] for p in passages})} identities, "
             f"{len({p['site'] for p in passages})} sites. Queries: camera B; gallery: camera A. "
             "[95%]: bootstrap over query identities.", "",
             "| crop | gallery | rank-1 | rank-5 | mAP | " + " | ".join(n.replace("rank-1 ", "rank-1, ") for n, _ in HARD)
             + " | wrong top-1: " + " / ".join(WRONG) + " |", "|" + "---|" * (6 + len(HARD))]
    results = {}
    for crop in args.crops:
        feats, ok = passage_features(passages, crop, args.method, embedder)
        np.savez_compressed(args.out / f"features_{name}_{crop}.npz", feats=feats, ok=ok)
        for gallery in ("site", "pooled"):
            res = summarize(rank_queries(passages, feats, ok, gallery == "pooled"), np.random.default_rng(args.seed))
            results[f"{crop}/{gallery}"] = res
            f = lambda k: f"{res[k]['value']:.3f} [{res[k]['ci'][0]:.2f}, {res[k]['ci'][1]:.2f}]"  # noqa: E731
            w = res["wrong top-1"]
            lines.append(f"| {crop} | {gallery} | {f('rank-1')} | {f('rank-5')} | {f('mAP')} | "
                         + " | ".join(f"{f(n)} (n={res[n]['n_queries']})" for n, _ in HARD) + " | "
                         + " / ".join(str(w[k]) for k in WRONG) + " |")
    (args.out / f"results_{name}.json").write_text(json.dumps(results, indent=1))
    (args.out / f"report_{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
