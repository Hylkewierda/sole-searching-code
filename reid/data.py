"""Passages for re-identification, read from rendered sites (generator/scene_pairs.py).

A passage is one walk of one identity past one camera: a few frames, each with the walker's shoe boxes.
The same structure is meant for real recordings later (boxes from the detector instead of ground truth).
"""

import json
from pathlib import Path


def load_renders(root, sites=None):
    """All finished sites under root (renders/<out>), or only the site indices in `sites`.
    Returns a list of passages:
      {"site", "camera", "identity", "passage", "uid": "<site>_<identity>",
       "model", "person", "shared_shoe_with", "shared_person_with",
       "variant", "outfit", "body", "shared_shape_with", "twin_of", "twin_keeps",
       "frames": [{"image": Path, "boxes": [[x1, y1, x2, y2], ...]}]}
    The v2 fields (scene_pairs.py, reid_v2) default to v1's meaning: variant 0, outfit = body = person."""
    root = Path(root)
    out = []
    for sd in sorted(root.glob("site_*")):
        if not (sd / "site.json").exists():
            continue
        meta = json.loads((sd / "site.json").read_text())
        if sites is not None and meta["site"] not in sites:
            continue
        idents = {r["identity"]: r for r in meta["identities"]}
        by = {}
        for line in (sd / "frames.jsonl").read_text().splitlines():
            r = json.loads(line)
            boxes = [s["box_px"] for s in r["shoes"] if s["labeled"]]
            by.setdefault((r["camera"], r["identity"], r["passage"]), []).append(
                {"image": sd / "images" / f"{r['image']}.jpg", "boxes": boxes})
        for (cam, ident, p), frames in sorted(by.items()):
            r = idents[ident]
            out.append({"site": meta["site"], "camera": cam, "identity": ident, "passage": p,
                        "uid": f"{meta['site']}_{ident}", "model": r["model"], "person": r["person"],
                        "shared_shoe_with": r["shared_shoe_with"], "shared_person_with": r["shared_person_with"],
                        "variant": r.get("variant", 0), "outfit": r.get("outfit", r["person"]),
                        "body": r.get("body", r["person"]), "shared_shape_with": r.get("shared_shape_with"),
                        "twin_of": r.get("twin_of"), "twin_keeps": r.get("twin_keeps"),
                        "frames": frames})
    return out


def first_sites(passages, n, skip=0):
    """The passages of the n lowest sites after the skip lowest, so a smaller set lies inside a larger one; all with
    n None."""
    if n is None:
        return passages
    keep = set(sorted({p["site"] for p in passages})[skip:skip + n])
    return [p for p in passages if p["site"] in keep]
