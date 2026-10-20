import blenderproc as bproc  # must be the first import

"""Render every shoe model on its own with a transparent background, for the Flying Shoes
baseline (rendered shoes pasted onto real or random backgrounds, after Flying Chairs).

Per model and per setup (upright, heel lifted or lying on its side) the shoe is lit by a random
HDRI and seen from several random low camera positions. Writes per view
  cutouts/<model>_<setup>_<view>.png   RGBA, cropped to the shoe
  cutouts/index.json                   model, type, setup, camera elevation/azimuth per file

Run with:
    blenderproc run generator/render_cutouts.py configs/v1.yaml output/cutouts \
        --setups 3 --views 4 --blender-install-path ./blender
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
import yaml
from mathutils import Matrix
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))
from scene_v1 import load_shoe_models, paths, repo_path, uniform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("output_dir")
    ap.add_argument("--setups", type=int, default=3, help="shoe placements per model")
    ap.add_argument("--views", type=int, default=4, help="camera views per placement")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    paths.require_data_root()
    out = paths.data_path(args.output_dir, paths.RENDERS)
    out.mkdir(parents=True, exist_ok=True)
    bproc.init()
    bproc.renderer.set_max_amount_of_samples(32)
    bproc.renderer.set_noise_threshold(0.05)
    bproc.renderer.set_output_format(enable_transparency=True)
    bproc.camera.set_resolution(args.size, args.size)

    types = {}
    if cfg["shoes"].get("types"):
        with open(repo_path(cfg["shoes"]["types"])) as f:
            types = {r["id"]: r for r in csv.DictReader(f)}
    exclude = set(cfg["shoes"].get("exclude", []))
    models = load_shoe_models(cfg["shoes"]["dirs"], set(cfg["shoes"].get("flip_toe", [])), types,
                              cfg["shoes"].get("objaverse_length_m", 0.27), exclude)
    for m in exclude & set(models):
        for t in models.pop(m):
            bpy.data.objects.remove(t, do_unlink=True)
    hdris = sorted(repo_path(cfg["lighting"]["dir"]).glob("*.hdr"))
    print(f"{len(models)} shoe models, {len(hdris)} HDRIs", flush=True)

    index = []
    for mi, mid in enumerate(sorted(models)):
        for setup in range(args.setups):
            rng = np.random.default_rng([args.seed, mi, setup])
            tmpl = models[mid][int(rng.integers(2))]
            ob = tmpl.copy()
            bpy.context.scene.collection.objects.link(ob)
            ob.hide_render = False
            length, width, height = list(tmpl["dims"])[:3]
            kind = ["upright", "heel_lifted", "lying"][setup % 3]
            if kind == "upright":
                m = Matrix.Identity(4)
            elif kind == "heel_lifted":   # walking: heel up around the toe
                pitch = math.radians(uniform(rng, [10, 35]))
                m = Matrix.Translation((length / 2, 0, 0)) @ Matrix.Rotation(pitch, 4, "Y") @ Matrix.Translation((-length / 2, 0, 0))
            else:                         # kicked off: on its side
                m = Matrix.Translation((0, 0, width / 2)) @ Matrix.Rotation(math.pi / 2 * rng.choice([-1, 1]), 4, "X")
            ob.matrix_world = m
            bproc.world.set_world_background_hdr_img(str(hdris[rng.integers(len(hdris))]),
                                                     strength=uniform(rng, [0.5, 2.0]),
                                                     rotation_euler=[0, 0, uniform(rng, [0, 2 * math.pi])])
            bproc.utility.reset_keyframes()
            center = np.array(ob.matrix_world.translation) + np.array([0, 0, 0.05])
            views = []
            for v in range(args.views):
                # mostly low elevations: the target camera is close to the ground
                elev = math.radians(uniform(rng, [-3, 12]) if rng.random() < 0.7 else uniform(rng, [12, 45]))
                azim = uniform(rng, [0, 2 * math.pi])
                dist = uniform(rng, [0.6, 0.9])
                loc = center + dist * np.array([math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim),
                                                math.sin(elev)])
                rot = bproc.camera.rotation_from_forward_vec(center - loc)
                bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot), frame=v)
                views.append((round(math.degrees(elev), 1), round(math.degrees(azim), 1)))
            bproc.camera.set_intrinsics_from_blender_params(lens=math.radians(35), lens_unit="FOV")
            data = bproc.renderer.render()
            for v, rgba in enumerate(data["colors"]):
                a = rgba[..., 3]
                ys, xs = np.nonzero(a > 8)
                if len(xs) < 50:
                    continue
                crop = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                name = f"{mid}_{kind}_{v}.png"
                Image.fromarray(crop.astype(np.uint8), "RGBA").save(out / name)
                index.append({"file": name, "model": mid, "type": tmpl.get("shoe_type", "closed"), "setup": kind,
                              "elevation_deg": views[v][0], "azimuth_deg": views[v][1]})
            bpy.data.objects.remove(ob, do_unlink=True)
        print(f"model {mi + 1}/{len(models)} {mid}: {len(index)} cutouts", flush=True)
        (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
