"""Download a seeded random selection of shoes from Google Scanned Objects (CC-BY 4.0).

GSO on Gazebo Fuel has no category field, so shoes are found by keywords in the model
name and description. Check the thumbnails after downloading and list non-shoes in
EXCLUDE; rerunning then fills the gap with the next models in the seeded order.

  python generator/fetch_gso_shoes.py --count 45
"""

import sys
import argparse
import csv
import io
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths
SHOES = paths.ASSETS / "shoes"   # downloads go to the share
API = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"
HEADERS = {"User-Agent": "lowview-synth (BSc thesis, University of Amsterdam)"}
SEED = 0
KEEP = ("meshes/", "materials/", "thumbnails/", "metadata.pbtxt", "model.sdf", "model.config")

KEYWORDS = re.compile(
    r"\b(shoes?|sneakers?|boots?|sandals?|slippers?|loafers?|oxfords?|moccasins?|clogs?|trainers?|"
    r"pumps?|wingtip|chukka|espadrilles?|slip[- ]on|high[- ]top|mules?|flip[- ]flops?|footwear|"
    r"running|chuck taylor)\b", re.I)
NEGATIVE = re.compile(r"(shoe ?horn|shoe ?polish|shoebox|doll|toy|lego|charger|booster|bootcamp|"
                      r"pump dispenser|sock|insole|laces)", re.I)
EXCLUDE = {"HyperX_Cloud_II_Headset_Gun_Metal"}   # model names that turned out not to be (wearable) shoes


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return json.load(r)


def list_models():
    models, page = [], 1
    while True:
        try:
            batch = get_json(f"{API}?per_page=100&page={page}")
        except urllib.error.HTTPError:
            break
        if not isinstance(batch, list) or not batch:
            break
        models += batch
        page += 1
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=45, help="total GSO shoes wanted in assets/shoes")
    args = ap.parse_args()

    models = list_models()
    candidates = sorted(
        m["name"] for m in models
        if KEYWORDS.search(m["name"].replace("_", " ") + " " + m["description"])
        and not NEGATIVE.search(m["name"].replace("_", " ") + " " + m["description"])
        and m["name"] not in EXCLUDE
    )
    order = candidates[:]
    random.Random(SEED).shuffle(order)
    present = {p.name for p in SHOES.iterdir() if (p / "meshes" / "model.obj").exists()}
    present_gso = [n for n in present if n in candidates]
    wanted = [n for n in order if n not in present][: max(0, args.count - len(present_gso))]
    print(f"{len(models)} GSO models, {len(candidates)} shoe candidates, "
          f"{len(present_gso)} present, downloading {len(wanted)}")

    csv_path = REPO / "assets" / "assets.csv"
    with open(csv_path) as f:
        known = {row["id"] for row in csv.DictReader(f)}
    rows = []
    for i, name in enumerate(wanted, 1):
        req = urllib.request.Request(f"{API}/{name}.zip", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for member in z.namelist():
                if member.startswith(KEEP) and not member.endswith("/"):
                    dest = SHOES / name / member
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(member))
        if name not in known:
            rows.append({"id": name, "type": "shoe", "source": "Google Scanned Objects",
                         "url": f"https://fuel.gazebosim.org/1.0/GoogleResearch/models/{name}",
                         "license": "CC-BY-4.0", "attribution": "Google Research (Downs et al. 2022)"})
        print(f"[{i}/{len(wanted)}] {name} ({len(data) / 1e6:.1f} MB)", flush=True)

    if rows:
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=["id", "type", "source", "url", "license", "attribution"]).writerows(rows)
    print(f"{len(rows)} new rows in {csv_path}")


if __name__ == "__main__":
    main()
