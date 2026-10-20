import blenderproc as bproc  # must be the first import

"""Smoke test: render a placeholder object on a floor from a low camera and write YOLO labels.

Run with:
    blenderproc run generator/hello_scene.py configs/hello.yaml output/hello
"""

import argparse
import os

import numpy as np
import yaml
from PIL import Image

SHOE_CATEGORY_ID = 1

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("output_dir")
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

bproc.init()
np.random.seed(cfg["seed"])

# Scene: floor plus a shoe-sized placeholder box (30 x 11 x 10 cm)
floor = bproc.object.create_primitive("PLANE", scale=[10, 10, 1])
floor.set_cp("category_id", 0)
shoe = bproc.object.create_primitive("CUBE", scale=[0.15, 0.055, 0.05], location=[0, 1.0, 0.05])
shoe.set_cp("category_id", SHOE_CATEGORY_ID)

light = bproc.types.Light()
light.set_type("SUN")
light.set_energy(3)
light.set_rotation_euler([0.6, 0.2, 0.0])

width, height = cfg["resolution"]
bproc.camera.set_resolution(width, height)

# Low camera poses. Blender cameras look along local -Z; rotating x by 90 deg makes it look along +Y.
for _ in range(cfg["num_images"]):
    cam_height = np.random.uniform(*cfg["camera"]["height_m"])
    pitch = np.deg2rad(np.random.uniform(*cfg["camera"]["pitch_deg"]))
    location = [np.random.uniform(-0.3, 0.3), 0.0, cam_height]
    rotation = [np.pi / 2 - pitch, 0, np.random.uniform(-0.3, 0.3)]
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(location, rotation))

bproc.renderer.set_max_amount_of_samples(cfg["render"]["samples"])
bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance"])
data = bproc.renderer.render()

img_dir = os.path.join(args.output_dir, "images")
lbl_dir = os.path.join(args.output_dir, "labels")
os.makedirs(img_dir, exist_ok=True)
os.makedirs(lbl_dir, exist_ok=True)

for i, (rgb, inst_map, attrs) in enumerate(
    zip(data["colors"], data["instance_segmaps"], data["instance_attribute_maps"])
):
    Image.fromarray(rgb).save(os.path.join(img_dir, f"{i:06d}.png"))
    lines = []
    for attr in attrs:
        if attr["category_id"] != SHOE_CATEGORY_ID:
            continue
        ys, xs = np.nonzero(inst_map == attr["idx"])
        if len(xs) == 0:
            continue
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(os.path.join(lbl_dir, f"{i:06d}.txt"), "w") as f:
        f.write("\n".join(lines))
