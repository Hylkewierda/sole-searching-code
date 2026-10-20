"""Download curated models listed in a CSV: distractors (default) or footwear.

Run with host Python (not blenderproc). Objaverse models (CC-BY 4.0, picked by eye from
Objaverse-LVIS thumbnails for realism, 2026-09-30/10-01) come as .glb; Poly Haven models
(CC0) as glTF with 1k textures. Every asset is appended to assets/assets.csv. Already
downloaded assets are skipped; rows without a download url (assets already present) too.

  python3 generator/fetch_distractors.py                  # assets/distractors/<category>/<id>/
  python3 generator/fetch_distractors.py --footwear       # assets/shoes/<id>/  (from footwear_assets.csv)
"""

import sys
import argparse
import csv
import json
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths
ASSETS = paths.ASSETS   # downloads go to the share; assets.csv stays in the repository
LISTS = {"distractors": REPO / "generator" / "distractor_assets.csv",
         "footwear": REPO / "generator" / "footwear_assets.csv"}
HEADERS = {"User-Agent": "lowview-synth (BSc thesis, University of Amsterdam)"}
RES = "1k"


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return json.load(r)


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=300) as r:
        tmp.write_bytes(r.read())
    tmp.rename(dest)


def fetch(row, kind):
    if kind == "footwear":
        out = ASSETS / "shoes" / row["id"]
    else:
        out = ASSETS / "distractors" / row["category"] / row["id"]
    if row["download"] == "polyhaven":
        gltf = get_json(f"https://api.polyhaven.com/files/{row['id']}")["gltf"][RES]["gltf"]
        dest = out / Path(gltf["url"]).name
        if not dest.exists():
            for rel, inc in gltf.get("include", {}).items():
                if not (out / rel).exists():
                    download(inc["url"], out / rel)
            download(gltf["url"], dest)
    else:
        dest = out / f"{row['id']}.glb"
        if not dest.exists():
            download(row["download"], dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--footwear", action="store_true")
    kind = "footwear" if ap.parse_args().footwear else "distractors"
    csv_path = REPO / "assets" / "assets.csv"
    with open(csv_path) as f:
        known = {row["id"] for row in csv.DictReader(f)}
    new_rows, failed = [], []
    rows = [r for r in csv.DictReader(open(LISTS[kind])) if r["download"]]
    for i, row in enumerate(rows):
        group = row["type"] if kind == "footwear" else row["category"]
        try:
            fetch(row, kind)
        except Exception as e:  # keep going; a dead link only removes one model
            failed.append((row["id"], repr(e)))
            continue
        if row["id"] not in known:
            attribution = row["attribution"]
            if row["license"].startswith("CC-BY"):
                attribution = f'"{row["name"]}" by {row["attribution"]} (Sketchfab), via Objaverse'
            new_rows.append({"id": row["id"], "type": "shoe" if kind == "footwear" else f"distractor_{group}",
                             "source": row["source"],
                             "url": row["url"], "license": row["license"], "attribution": attribution})
            known.add(row["id"])
        print(f"{i + 1}/{len(rows)} {group}: {row['name']}", flush=True)
    if new_rows:
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "type", "source", "url", "license", "attribution"])
            w.writerows(new_rows)
    print(f"{len(new_rows)} new rows in {csv_path}; {len(failed)} failed")
    for fid, err in failed:
        print("  failed:", fid, err)


if __name__ == "__main__":
    main()
