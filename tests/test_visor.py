import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator"))

from visor import apply_visor, mask_instances, pupil_share, row_share, sample_visor  # noqa: E402

CFG = {"enabled": True, "probability": 1.0, "product_share": 1.0, "cutoff_deg_product": [4.0, 4.0],
       "cutoff_deg": [5.5, 15.0], "pupil_r_mm": 1.3, "depth_mm": 11.4, "min_share": 0.25,
       "exposure_comp": [1.0, 1.0], "housing_level": [10, 10], "max_gain": 4.0}


def product():
    return sample_visor(np.random.default_rng(0), CFG)


def test_product_geometry_matches_housing():
    p = product()
    assert abs(p["tip_below_centre_mm"] - 0.50) < 0.01   # hardware/behuizing: tip 0.50 mm below lens centre


def test_floor_light_share_matches_housing_table():
    """Same numbers as the housing README: floor at 10 cm below the lens, camera level."""
    p = product()
    for d, want in ((0.5, 1.00), (1, 0.80), (2, 0.53), (4, 0.39)):
        y = -0.10 / d
        got = float(pupil_share(-p["tip_below_centre_mm"] - p["depth_mm"] * y, p["pupil_r_mm"]))
        assert abs(got - want) < 0.015, (d, got)


def test_rows_dark_above_cutoff_and_lit_below():
    p = product()
    fy, cy, h = 457.0, 240.0, 480
    s = row_share(h, fy, cy, p)
    cut_row = cy - fy * math.tan(math.radians(4.0))
    assert s[: int(cut_row) - 1].max() < 1e-6          # nothing from above 4 deg
    assert s[-1] > 0.999 and np.all(np.diff(s) >= -1e-12)   # brighter towards the bottom


def test_mask_hides_rows_and_keeps_others():
    p = product()
    s = row_share(480, 457.0, 240.0, p)
    inst = np.full((480, 640), 3, dtype=np.int32)
    m = mask_instances(inst, s, p["min_share"])
    hidden = s < p["min_share"]
    assert not (m[hidden] == 3).any() and (m[~hidden] == 3).all()
    assert (inst == 3).all()                              # input untouched


def test_apply_darkens_top_and_keeps_bottom():
    p = product()
    s = row_share(480, 457.0, 240.0, p)
    img = np.full((480, 640, 3), 120, dtype=np.uint8)
    out, info = apply_visor(img, s, p)
    assert out[:100].mean() < 20                         # housing: dark grey
    assert out[-10:].mean() >= 120                       # lit floor, brightened by auto exposure
    assert 1.0 < info["gain"] <= 4.0 and info["first_visible_row"] > 200


def test_off_draws_nothing():
    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    assert sample_visor(rng, {"enabled": False}) is None and rng.bit_generator.state == state
