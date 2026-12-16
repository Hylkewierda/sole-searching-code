"""Privacy visor over the lens: a small roof above the camera that is part of the housing.

The visor tip sits about 11 mm in front of the entrance pupil, far too close to be in focus. It does
not draw an edge in the image: it shades part of the pupil. A scene point at normalised image height
y = (cy - row) / fy (positive = above the optical axis) is seen through the part of the pupil below the
plane from the point to the visor tip. With the tip t mm below the pupil centre and L mm in front of
it, that plane crosses the pupil at c = -t - L * y (mm from the centre), and the open share of a round
pupil of radius r is the area of the circle below c. The visor is fixed to the camera, so the shading
depends only on the image row (also under camera pitch and roll), not on the column or the scene.

The housing is designed by its cutoff angle: the highest elevation above the optical axis from which
any light still reaches the pupil (share 0 from there up). With the real pupil, t = r - L * tan(cutoff).
Product geometry (11 mm visor, lens 0.4 mm behind the front face, tip 0.50 mm below the lens centre,
pupil about 2.6 mm): L = 11.4 mm, r = 1.3 mm, cutoff 4.0 deg.

Labels follow what is visible: a pixel in a row that gets less than `min_share` of the light counts as
hidden, as if the visor were an occluder. The image is darkened in linear light, partly compensated by
auto exposure, and the dark part settles on a faint grey (sensor black level plus stray light).

Pure numpy, no Blender: scene_v1.py calls it, tests import it directly.
"""
import math

import numpy as np


def pupil_share(c, r):
    """Open share of a round pupil of radius r below a straight edge at signed distance c from its centre."""
    c = np.clip(np.asarray(c, dtype=np.float64) / r, -1.0, 1.0)
    th = np.arccos(c)
    return 1.0 - (th - np.sin(th) * np.cos(th)) / math.pi


def sample_visor(rng, cfg):
    """Draw the visor of one image from cfg (the `visor` block of effects), or None when off."""
    if not cfg or not cfg.get("enabled", False) or rng.random() >= cfg.get("probability", 1.0):
        return None
    product = rng.random() < cfg.get("product_share", 1.0)
    lo, hi = cfg["cutoff_deg_product"] if product else cfg["cutoff_deg"]
    cutoff = float(rng.uniform(lo, hi))
    r, depth = float(cfg["pupil_r_mm"]), float(cfg["depth_mm"])
    lo, hi = cfg["exposure_comp"]
    return {"product": bool(product), "cutoff_deg": round(cutoff, 2), "pupil_r_mm": r, "depth_mm": depth,
            "tip_below_centre_mm": round(r - depth * math.tan(math.radians(cutoff)), 3),
            "exposure_comp": round(float(rng.uniform(lo, hi)), 3),
            "housing_level": round(float(rng.uniform(*cfg["housing_level"])), 1),
            "min_share": float(cfg["min_share"]), "max_gain": float(cfg["max_gain"])}


def row_share(height, fy, cy, p):
    """Share of the pupil that sees each image row (array of length height)."""
    y = (cy - (np.arange(height) + 0.5)) / fy
    return pupil_share(-p["tip_below_centre_mm"] - p["depth_mm"] * y, p["pupil_r_mm"])


def apply_visor(colors, share, p):
    """Darken an 8-bit sRGB image row by row in linear light, with partial auto-exposure compensation.
    Returns the new uint8 image and info for the meta file."""
    lin = (np.asarray(colors, dtype=np.float32)[..., :3] / 255.0) ** 2.2
    before = float(lin.mean())
    shaded = lin * share[:, None, None].astype(np.float32)
    after = float(shaded.mean())
    gain = 1.0
    if after > 1e-6 and before > 0:
        gain = float(min(p["max_gain"], (before / after) ** p["exposure_comp"]))
    floor = (p["housing_level"] / 255.0) ** 2.2
    out = shaded * gain + floor * (1.0 - share[:, None, None].astype(np.float32))
    out = (np.clip(out, 0.0, 1.0) ** (1 / 2.2)) * 255.0
    hidden = share < p["min_share"]
    info = dict(p, gain=round(gain, 3),
                hidden_rows=int(hidden.sum()),
                first_visible_row=int(np.argmax(~hidden)) if (~hidden).any() else int(len(share)),
                full_light_row=int(np.argmax(share >= 0.999)) if (share >= 0.999).any() else int(len(share)))
    return out.round().astype(np.uint8), info


def mask_instances(inst_map, share, min_share):
    """Instance map with the rows the visor hides set to an id no object has, so every label (shoes,
    persons, dogs) only covers what is still visible."""
    hidden = share < min_share
    if not hidden.any():
        return inst_map
    out = np.array(inst_map, copy=True)
    out[hidden, ...] = np.iinfo(out.dtype).max if np.issubdtype(out.dtype, np.integer) else -1
    return out
