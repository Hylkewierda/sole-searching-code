import blenderproc as bproc  # must be the first import

"""Run the generator and independently audit boxes against retained instance masks.

Use the same arguments as scene_v1.py. Only use for small verification batches;
retains masks in RAM and adds diagnostics under output/review/.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generator"))
import scene_v1

original_render = bproc.renderer.render
captured = []


def capture(*args, **kwargs):
    data = original_render(*args, **kwargs)
    captured.extend(zip(data["instance_segmaps"], data["instance_attribute_maps"]))
    return data


bproc.renderer.render = capture
scene_v1.main()
out = Path(sys.argv[2])
paths = sorted((out / "meta").glob("*.json"))
assert len(paths) == len(captured), "Use a fresh output directory for a complete mask audit"
dest = out / "review"
dest.mkdir(exist_ok=True)
checked = 0
for path, (mask, attributes) in zip(paths, captured):
    meta = json.loads(path.read_text())
    by_name = {a["name"]: a["idx"] for a in attributes}
    im = Image.open(out / "images" / f"{path.stem}.jpg").convert("RGB")
    pixels = np.array(im)
    for shoe in meta["shoes"]:
        instance_id = by_name.get(shoe["name"])
        selection = mask == instance_id if instance_id is not None else np.zeros(mask.shape, dtype=bool)
        ys, xs = np.nonzero(selection)
        assert len(xs) == shoe["visible_px"]
        if shoe["labeled"]:
            expected = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            assert expected == shoe["box_px"], (path, shoe["name"])
            checked += 1
        pixels[selection] = (pixels[selection] * .5 + np.array([255, 40, 160]) * .5).astype(np.uint8)
    im = Image.fromarray(pixels)
    draw = ImageDraw.Draw(im)
    for shoe in meta["shoes"]:
        if shoe["labeled"]:
            draw.rectangle(shoe["box_px"], outline=(40, 255, 90), width=2)
    im.save(dest / f"{path.stem}_mask.png")
report = {"images": len(paths), "visible_pixel_boxes_verified": checked}
(dest / "mask_audit.json").write_text(json.dumps(report, indent=2) + "\n")
print("MASK AUDIT:", report)
