"""Download a seeded random selection of CC0 Poly Haven textures and HDRIs.

Run with host Python (not blenderproc). Every downloaded asset is appended to
assets/assets.csv. Already downloaded assets are skipped, so the script can be rerun.

  python generator/fetch_polyhaven.py
"""

import sys
import csv
import json
import random
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths
ASSETS = paths.ASSETS   # downloads go to the share
API = "https://api.polyhaven.com"
HEADERS = {"User-Agent": "lowview-synth (BSc thesis, University of Amsterdam)"}
SEED = 0
RES = "1k"

# (asset type, Poly Haven category, how many, target folder)
SELECTION = [
    ("textures", "floor", 40, "floors"),
    ("textures", "fabric", 20, "fabrics"),
    ("hdris", "urban", 25, "hdris"),
    ("hdris", "indoor", 20, "hdris"),
    ("hdris", "nature", 10, "hdris"),
]
TEXTURE_MAPS = {"Diffuse": "diff", "nor_gl": "nor_gl", "Rough": "rough"}


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return json.load(r)


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r:
        dest.write_bytes(r.read())


def fetch_texture(asset_id, folder):
    files = get_json(f"{API}/files/{asset_id}")
    out = ASSETS / folder / asset_id
    for key, short in TEXTURE_MAPS.items():
        if key not in files:
            continue
        dest = out / f"{asset_id}_{short}_{RES}.jpg"
        if not dest.exists():
            download(files[key][RES]["jpg"]["url"], dest)
    return out


def fetch_hdri(asset_id, folder):
    files = get_json(f"{API}/files/{asset_id}")
    dest = ASSETS / folder / f"{asset_id}_{RES}.hdr"
    if not dest.exists():
        download(files["hdri"][RES]["hdr"]["url"], dest)
    return dest


def main():
    csv_path = REPO / "assets" / "assets.csv"   # attribution list stays in the repository
    known = set()
    if csv_path.exists():
        with open(csv_path) as f:
            known = {row["id"] for row in csv.DictReader(f)}

    rng = random.Random(SEED)
    chosen = set()
    new_rows = []
    for asset_type, category, n, folder in SELECTION:
        ids = sorted(get_json(f"{API}/assets?t={asset_type}&c={category}"))
        ids = [i for i in ids if i not in chosen]
        picked = rng.sample(ids, min(n, len(ids)))
        for asset_id in picked:
            chosen.add(asset_id)
            (fetch_texture if asset_type == "textures" else fetch_hdri)(asset_id, folder)
            if asset_id not in known:
                kind = {"floors": "floor", "fabrics": "fabric", "hdris": f"hdri_{category}"}[folder]
                new_rows.append({"id": asset_id, "type": kind, "source": "Poly Haven",
                                 "url": f"https://polyhaven.com/a/{asset_id}", "license": "CC0",
                                 "attribution": ""})
                known.add(asset_id)
        print(f"{asset_type}/{category}: {len(picked)} assets in assets/{folder}")

    if new_rows:
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "type", "source", "url", "license", "attribution"])
            w.writerows(new_rows)
    print(f"{len(new_rows)} new rows in {csv_path}")


if __name__ == "__main__":
    main()
