"""Where the renders-only model goes wrong on the development days (3-5 Nov), to choose what to render next.

Only for the development set: never run this on the test days, it is meant to steer choices.
Model: M3 D on the v1 renders (reid_v1/m3_D_s*, 5 seeds), hour before, no time, from the cached features.

Per hand-matched pair: share of seeds with the correct passage at place 1, the mean rank, the candidates, the
minutes between entrance and exit, crop counts, size and look of the crops, and the most confused wrong passage.
Writes <dir>/eval/errors/{errors.json,errors.md} and contact sheets sheet_*.jpg (exit | correct entrance |
most confused wrong entrance) of the pairs that fail in most seeds.

    python -m reid.real_errors <dev dir>
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from reid.real_checks import SEEDS, rank_of

THUMB = 120
PER_SHEET = 10


def load_feats(run, s):
    d = np.load(run / "eval" / "feats" / f"m3_D_s{s}.npz")
    return d["feats"], d["ok"]


def look(run, p):
    """Mean pixel area, brightness and saturation of the D crops of a passage."""
    area, val, sat = [], [], []
    for rel in p["crops"].get("D", []):
        im = Image.open(run / "crops" / rel).convert("RGB")
        area.append(im.size[0] * im.size[1])
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255
        sat.append(hsv[..., 1].mean())
        val.append(hsv[..., 2].mean())
    return (float(np.mean(area)) if area else 0.0, float(np.mean(val)) if val else 0.0,
            float(np.mean(sat)) if sat else 0.0)


def thumbs(run, p, n=3):
    out = []
    for rel in p["crops"].get("D", [])[:n]:
        im = Image.open(run / "crops" / rel).convert("RGB")
        im.thumbnail((THUMB, THUMB))
        out.append(im)
    return out


def sheet(run, rows, path):
    """rows: (title, [exit passage], [correct passages], [wrong passage])"""
    W = 3 * (3 * (THUMB + 4) + 16)
    H = len(rows) * (THUMB + 22) + 26
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for c, t in enumerate(("exit", "correct entrance", "most confused wrong entrance")):
        d.text((c * W // 3 + 4, 6), t, fill="black")
    y = 26
    for title, *groups in rows:
        d.text((4, y), title, fill="black")
        for c, group in enumerate(groups):
            x = c * W // 3 + 4
            ims = [im for p in group for im in thumbs(run, p)][:3]
            for im in ims:
                img.paste(im, (x, y + 14))
                x += THUMB + 4
        y += THUMB + 22
    img.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--max-dwell", type=float, default=60)
    ap.add_argument("--fail-below", type=float, default=0.5, help="sheet: place 1 in fewer than this share of seeds")
    args = ap.parse_args()
    run = args.dir
    passages = json.loads((run / "passages.json").read_text())
    labels = json.loads((run / "matches.json").read_text())
    by_id = {p["id"]: p for p in passages}
    index = {p["id"]: i for i, p in enumerate(passages)}
    gallery = [p for p in passages if p["camera"] == "in"]
    queries = [(p, set(labels[p["id"]]["match"])) for p in passages
               if p["camera"] == "out" and labels.get(p["id"], {}).get("label") == "match"]
    feats = [load_feats(run, s) for s in SEEDS]

    rows = []
    for q, match in queries:
        cands = [p for p in gallery if p["t1"] <= q["t0"] and p["t0"] >= q["t0"] - 60 * args.max_dwell]
        rk, wrong_votes, sims_ok, sims_bad = [], {}, [], []
        for f, ok in feats:
            ids = [p["id"] for p in cands if ok[index[p["id"]]]]
            if not ok[index[q["id"]]] or not ids:
                continue
            sims = f[[index[i] for i in ids]] @ f[index[q["id"]]]
            r = rank_of(ids, match, sims)
            if r is None:
                continue
            rk.append(r[0])
            order = np.argsort(-sims, kind="stable")
            wrong = [ids[j] for j in order if ids[j] not in match]
            if wrong:
                wrong_votes[wrong[0]] = wrong_votes.get(wrong[0], 0) + 1
                sims_bad.append(float(sims[order[[k for k, j in enumerate(order) if ids[j] not in match][0]]]))
            sims_ok.append(float(max(s for i, s in zip(ids, sims) if i in match)))
        if not rk:
            continue
        top_wrong = max(wrong_votes, key=wrong_votes.get) if wrong_votes else None
        m0 = min(by_id[m]["t0"] for m in match)
        area, val, sat = look(run, q)
        w = by_id[top_wrong] if top_wrong else None
        rows.append({
            "query": q["id"], "match": sorted(match), "place1": float(np.mean(np.array(rk) == 0)),
            "top5": float(np.mean(np.array(rk) < 5)), "mean_rank": float(np.mean(rk)), "candidates": len(cands),
            "dwell_min": (q["t0"] - m0) / 60, "hour": int(q["start"][11:13]),
            "crops_exit": len(q["crops"].get("D", [])), "crops_entr": sum(len(by_id[m]["crops"].get("D", [])) for m in match),
            "entrances": len(match), "area": area, "brightness": val, "saturation": sat,
            "sim_correct": float(np.mean(sims_ok)), "sim_wrong": float(np.mean(sims_bad)) if sims_bad else None,
            "top_wrong": top_wrong, "top_wrong_votes": wrong_votes.get(top_wrong, 0),
            "top_wrong_gap_min": (q["t0"] - w["t0"]) / 60 if w else None,
        })

    out = run / "eval" / "errors"
    out.mkdir(parents=True, exist_ok=True)
    (out / "errors.json").write_text(json.dumps(rows, indent=1))

    p1 = np.array([r["place1"] for r in rows])
    lines = [f"# Where M3 D (renders only) goes wrong, development days, {len(rows)} pairs", "",
             f"Place 1, hour before, no time: {p1.mean():.3f}. Pairs right in all 5 seeds: {(p1 == 1).sum()}, "
             f"in none: {(p1 == 0).sum()}, mixed: {((p1 > 0) & (p1 < 1)).sum()}.", "",
             "## Place 1 by thirds of each property (descriptive, 85 pairs)", "",
             "| property | low third | middle | high third | ranges |", "|---|---|---|---|---|"]
    for key in ("candidates", "dwell_min", "crops_exit", "crops_entr", "area", "brightness", "saturation", "hour"):
        v = np.array([r[key] for r in rows], dtype=float)
        edges = np.quantile(v, [1 / 3, 2 / 3])
        part = np.digitize(v, edges)
        cells = [f"{p1[part == k].mean():.2f} (n={int((part == k).sum())})" if (part == k).any() else "-" for k in range(3)]
        lines.append(f"| {key} | " + " | ".join(cells) + f" | cut at {edges[0]:.3g}, {edges[1]:.3g} |")
    lines += ["", "## Pairs that fail in most seeds", "",
              "| exit | place 1 | mean rank | candidates | minutes | most confused (seeds) | its minutes before exit |",
              "|---|---|---|---|---|---|---|"]
    fails = sorted([r for r in rows if r["place1"] < args.fail_below], key=lambda r: (r["place1"], -r["mean_rank"]))
    for r in fails:
        lines.append(f"| {r['query']} | {r['place1']:.1f} | {r['mean_rank']:.1f} | {r['candidates']} | "
                     f"{r['dwell_min']:.1f} | {r['top_wrong']} ({r['top_wrong_votes']}) | {r['top_wrong_gap_min']:.1f} |")
    (out / "errors.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    for k in range(0, len(fails), PER_SHEET):
        chunk = fails[k:k + PER_SHEET]
        sheet(run, [(f"#{k + i + 1} {r['query']}  place1 {r['place1']:.1f}  rank {r['mean_rank']:.1f}  "
                     f"{r['dwell_min']:.0f} min", [by_id[r["query"]]], [by_id[m] for m in r["match"]],
                     [by_id[r["top_wrong"]]] if r["top_wrong"] else []) for i, r in enumerate(chunk)],
              out / f"sheet_{k // PER_SHEET + 1}.jpg")
    good = [r for r in rows if r["place1"] == 1][:PER_SHEET]
    sheet(run, [(f"ok {r['query']}", [by_id[r["query"]]], [by_id[m] for m in r["match"]],
                 [by_id[r["top_wrong"]]] if r["top_wrong"] else []) for r in good], out / "sheet_ok.jpg")


if __name__ == "__main__":
    main()
