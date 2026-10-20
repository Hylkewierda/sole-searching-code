import blenderproc as bproc  # must be the first import

"""Render every footwear model (left template) from the side and from above.

    .venv/bin/blenderproc run scripts/audit_footwear.py output/footwear_audit \
        --blender-install-path ./blender

The toe must point RIGHT in both views (+X) and the sole must be at the bottom of the side
view; a red marker shows the estimated footbed height. Only models listed in
generator/footwear_assets.csv are audited. Writes contact_sheet.jpg.
"""

import csv
import math
import sys
from pathlib import Path

import bpy
import numpy as np
import yaml
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))
from scene_v1 import load_shoe_models  # noqa: E402

sys.path.insert(0, str(REPO))
import paths
out = paths.data_path(sys.argv[-1], paths.RENDERS)
out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(open(REPO / "configs" / "v1.yaml"))["shoes"]
types = {r["id"]: r for r in csv.DictReader(open(REPO / cfg["types"]))}

bproc.init()
bproc.renderer.set_max_amount_of_samples(16)
models = load_shoe_models(cfg["dirs"], set(cfg.get("flip_toe", [])), types, cfg.get("objaverse_length_m", 0.27),
                          set(cfg.get("exclude", [])))
hdri = sorted((paths.ASSETS / "hdris").glob("*.hdr"))[0]
bproc.world.set_world_background_hdr_img(str(hdri), strength=1.0)
bpy.ops.mesh.primitive_plane_add(size=20)
bproc.camera.set_resolution(256, 192)

tiles = []
for mid in sorted(m for m in models if m in types):
    left = models[mid][0]
    left.hide_render = False
    L, W, H = left["dims"]
    views = []
    for name, loc, rot in (("side", [0, -0.55, H / 2 + 0.02], [math.pi / 2, 0, 0]),
                           ("top", [0, 0, 0.6], [0, 0, 0])):
        bproc.utility.reset_keyframes()
        bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))
        views.append(Image.fromarray(bproc.renderer.render()["colors"][0]))
    left.hide_render = True
    tile = Image.new("RGB", (512, 192))
    tile.paste(views[0], (0, 0))
    tile.paste(views[1], (256, 0))
    d = ImageDraw.Draw(tile)
    # footbed marker on the side view (camera 0.55 m away, default 50 mm lens)
    K = bproc.camera.get_intrinsics_as_K_matrix()
    y_px = K[1][2] - K[1][1] * (left["footbed_m"] - (H / 2 + 0.02)) / 0.55
    d.line((0, y_px, 40, y_px), fill=(255, 0, 0), width=2)
    d.text((4, 4), f"{left['shoe_type']} {mid[:10]} fb={left['footbed_m'] * 100:.1f}cm", fill=(255, 255, 0))
    tile.save(out / f"{left['shoe_type']}_{mid}.jpg")
    tiles.append(tile)

cols = 4
sheet = Image.new("RGB", (512 * cols, 192 * ((len(tiles) + cols - 1) // cols)))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * 512, (i // cols) * 192))
sheet.save(out / "contact_sheet.jpg", quality=88)
print("audited", len(tiles))
