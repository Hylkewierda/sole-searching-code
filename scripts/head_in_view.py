"""Flag rendered images in which a person's head is (partly) in view.

For data from a camera that should only see legs, images that show a head (and so the upper body)
are unwanted. The check uses only meta/*.json, so it works on renders made before this script:
for every person with an upper body, the chin (hip + 0.68 m) and the top of the head (hip + 0.91 m,
see generator/people_geometry.py) are projected with the camera of that image. The distance of the
person is taken from the shoes (distance_m and the horizontal angle of proj_box_px). A head counts
as in view when the chin row lies below the top image edge minus a margin, with extra margin for
camera roll at the side of the image, and the person is within the image horizontally.

    python3 scripts/head_in_view.py <render_dir> [<render_dir> ...]   # writes <render_dir>/head_in_view.csv
"""
import csv
import json
import math
import sys
from pathlib import Path

from PIL import Image

CHIN_ABOVE_HIP_M = 0.68
TOP_ABOVE_HIP_M = 0.91
MARGIN_PX = 10


def heads_in_view(meta, width, height):
    """Return [(person, chin_row, top_row)] for every person whose head is (partly) in view."""
    cam = meta["camera"]
    fpx = width / 2 / math.tan(math.radians(cam["hfov_deg"] / 2))
    roll = math.tan(math.radians(abs(cam.get("roll_deg", 0.0))))
    found = []
    for g in meta.get("people_geometry", []):
        if not g.get("upper_body", True):
            continue
        shoes = [s for s in meta.get("shoes", []) if s.get("person") == g["person"] and s.get("proj_box_px")]
        if not shoes:
            continue
        xs = [(s["proj_box_px"][0] + s["proj_box_px"][2]) / 2 for s in shoes]
        x = sum(xs) / len(xs)
        depth = sum(s["distance_m"] * math.cos(math.atan((sx - width / 2) / fpx)) for s, sx in zip(shoes, xs)) / len(xs)
        if depth <= 0.05 or not -60 < x < width + 60:
            continue

        def row(z):
            return height / 2 - fpx * math.tan(math.atan((z - cam["height_m"]) / depth) + math.radians(cam["pitch_deg"]))

        chin, top = row(g["hip_height_m"] + CHIN_ABOVE_HIP_M), row(g["hip_height_m"] + TOP_ABOVE_HIP_M)
        if chin > -(MARGIN_PX + abs(x - width / 2) * roll):
            found.append((g["person"], round(chin), round(top)))
    return found


def main(dirs):
    for d in map(Path, dirs):
        metas = sorted((d / "meta").glob("*.json"))
        first = next(iter(sorted((d / "images").glob("*"))))
        width, height = Image.open(first).size
        n_flag = 0
        with open(d / "head_in_view.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "head_in_view", "persons", "min_chin_row"])
            for p in metas:
                found = heads_in_view(json.loads(p.read_text()), width, height)
                n_flag += bool(found)
                w.writerow([p.stem, int(bool(found)), " ".join(str(h[0]) for h in found),
                            min((h[1] for h in found), default="")])
        print(f"{d}: {n_flag} of {len(metas)} images with a head in view ({100 * n_flag / max(len(metas), 1):.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
