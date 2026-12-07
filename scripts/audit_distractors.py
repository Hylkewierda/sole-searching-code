import blenderproc as bproc  # must be the first import

"""Render every distractor template alone from a low camera, for a visual audit.

    .venv/bin/blenderproc run scripts/audit_distractors.py output/distractor_audit \
        --blender-install-path ./blender

Writes one 256x256 jpg per model plus contact_sheet.jpg (labelled category/index/id prefix).
Environment: AUDIT_CONFIG picks the config (default configs/v1.yaml), AUDIT_CATEGORIES
limits the audit to a comma-separated list of categories, e.g. the newly added ones.
"""

import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
import yaml
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))
from distractor_models import load_distractor_models  # noqa: E402

sys.path.insert(0, str(REPO))
import paths
out = paths.data_path(sys.argv[-1], paths.RENDERS)
out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(open(REPO / os.environ.get("AUDIT_CONFIG", "configs/v1.yaml")))["distractors"]
only = [c for c in os.environ.get("AUDIT_CATEGORIES", "").split(",") if c]

bproc.init()
bproc.renderer.set_max_amount_of_samples(16)
models = load_distractor_models(paths.data_path(cfg["dir"]) if cfg["dir"].startswith("assets") else REPO / cfg["dir"],
                                [c for c in cfg["category_weights"] if c != "leaf" and (not only or c in only)],
                                cfg.get("max_faces", 80000))
hdri = sorted((paths.ASSETS / "hdris").glob("*.hdr"))[0]
bproc.world.set_world_background_hdr_img(str(hdri), strength=1.0)
bpy.ops.mesh.primitive_plane_add(size=20)
floor_mat = bpy.data.materials.new("floor")
floor_mat.use_nodes = True
next(n for n in floor_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.4, 0.4, 0.38, 1)
bpy.context.active_object.data.materials.append(floor_mat)
bproc.camera.set_resolution(256, 256)

tiles = []
for cat, templates in models.items():
    for k, tmpl in enumerate(templates):
        tmpl.hide_render = False
        size = float(np.mean(cfg["size_range_m"][cat]))
        s = size / max(tmpl["dims"])
        tmpl.scale = (s,) * 3
        h = tmpl["dims"][2] * s
        dist = 2.2 * size
        cam = bproc.math.build_transformation_mat([0, -dist, 0.12], [math.pi / 2 - math.atan2(0.12 - h / 2, dist), 0, 0])
        bproc.utility.reset_keyframes()
        bproc.camera.add_camera_pose(cam)
        img = bproc.renderer.render()["colors"][0]
        tmpl.hide_render = True
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((4, 4), f"{cat}/{k} {tmpl['asset_id'][:8]}", fill=(255, 255, 0))
        im.save(out / f"{cat}_{k:02d}_{tmpl['asset_id']}.jpg")
        tiles.append(im)

cols = 10
sheet = Image.new("RGB", (256 * cols, 256 * ((len(tiles) + cols - 1) // cols)))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * 256, (i // cols) * 256))
sheet.save(out / "contact_sheet.jpg", quality=88)
print("audited", len(tiles))
