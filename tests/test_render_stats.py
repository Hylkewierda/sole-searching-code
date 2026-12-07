import json

import numpy as np
from PIL import Image, ImageFilter

from reid.render_stats import objective, render_stats


def _site(tmp_path, blur_walk):
    sd = tmp_path / "r" / "site_00000"
    (sd / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for role, h in (("near", 80), ("walk_by", 40)):
        for k in range(3):
            img = Image.fromarray((rng.random((480, 640, 3)) * 255).astype(np.uint8))
            if role == "walk_by" and blur_walk:
                img = img.filter(ImageFilter.GaussianBlur(3))
            stem = f"{role}_{k}"
            img.save(sd / "images" / f"{stem}.jpg", quality=95)
            rows.append({"image": stem, "role": role, "shoes": [
                {"labeled": True, "box_px": [100, 200, 200, 200 + h]}, {"labeled": False}]})
    (sd / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (sd / "site.json").write_text("{}")
    return tmp_path / "r"


def test_ratios(tmp_path):
    s = render_stats(_site(tmp_path, blur_walk=True))
    assert s["sites"] == 1 and s["near"]["crops"] == 3 and s["walk_by"]["crops"] == 3
    assert abs(s["ratio_height"] - 2.0) < 1e-9
    assert s["ratio_sharpness"] > 2


def test_objective_zero_at_target():
    t = {"ratio_height": 1.7, "ratio_sharpness": 4.0}
    assert objective(dict(t), t) == 0
    assert objective({"ratio_height": 3.4, "ratio_sharpness": 4.0}, t) == 1.0
