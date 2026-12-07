import blenderproc as bproc  # must be the first import

"""Rendered passages for re-identification (research question 4): the same shoe seen by two low cameras.

A site is one place with two fixed cameras, A and B (say entrance and exit). Each camera has its own floor,
light, pose, image effects and walking corridor, the same for every passage there, so all candidates in a
gallery share the background. Several identities walk past both cameras, a few times each; per passage a
handful of frames is kept, as the real camera does.

An identity is a shoe model (left and right) worn by a person: trousers, shirt, socks, skin, body proportions
and gait (walk_v1). With some probability an identity shares its shoe model or its person with an earlier
identity of the same site, so every gallery has look-alikes: the same shoes in other trousers, and the same
trousers on other shoes (config section `reid`).

Shoe models are split into train and test by a fixed draw (`--split`); no model is in both. People, floors,
HDRIs and distractors are shared between the splits.

v2 (configs/reid_v2.yaml), each part a config key that is off when missing, so reid_v1 renders as before:
  reid.trousers       trouser style, fabric and colour as counted on real passers-by (v1: any fabric, any tint)
  reid.socks          sock colours from a short list (v1: any colour)
  reid.shoe_variants  every shoe model in a few fixed colours (dyed), each a shoe of its own; some identities wear
                      an earlier identity's model in another colour
  reid.leg_control    a person is split in outfit and body; in the test sites some identities copy an earlier
                      identity's shoe and outfit on another body, or its shoe and body in another outfit
All new draws come from separate random streams, so cameras, passages and unchanged people stay as in v1.

v3 (configs/reid_v3_roles.yaml), off when missing:
  reid.camera_roles   at every site one camera, drawn at random, is `near` (close, slow walkers, short exposure)
                      and the other `walk_by` (farther, crossing, longer exposure), as the real entrance and exit
                      cameras. Only corridor distance, crossing, walking speed and exposure depend on the role;
                      they are redrawn from their own random streams, so all else of a site stays as in v1.

Per site (renders/<out>/site_<index>/):
  images/<cam>_id<ii>_p<p>_f<k>.jpg   render after motion blur and camera effects
  labels/<same stem>.txt              YOLO boxes per shoe of the walker (as v1)
  labels_pair/<same stem>.txt         YOLO box around both shoes of the walker
  frames.jsonl                        per frame: camera, identity, passage, time, per shoe box/visibility/blur
  site.json                           cameras, identities, persons, passages; written last, so its presence
                                      marks the site done

Built on the generator of pilot 9 (scene_v1.py, tag generator-final) and the walking sequences (scene_walk.py),
whose functions are imported, not changed. One walker per passage; no loose pairs, occluders or moving
bicycles. Each site is seeded by (seed, split, site), so any range renders the same images.

    bproc generator/scene_pairs.py configs/reid_v1.yaml reid_v1_train --split train --first-site 0 --num-sites 2
"""

import argparse
import colorsys
import csv
import json
import math
import sys
import time
import zlib
from pathlib import Path

import bpy
import numpy as np
import yaml
from mathutils import Vector
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))
sys.path.insert(0, str(REPO))
import paths  # noqa: E402
import scene_v1 as v1  # noqa: E402
import scene_walk as sw  # noqa: E402
from distractor_models import add_asset_distractors, load_distractor_models  # noqa: E402

CAMS = ("A", "B")
SPLITS = {"train": 0, "test": 1}


def split_models(model_ids, rc):
    perm = np.random.default_rng(rc["split_seed"]).permutation(len(model_ids))
    test = {model_ids[i] for i in perm[: int(round(rc["test_fraction"] * len(model_ids)))]}
    return {"train": [m for m in model_ids if m not in test], "test": [m for m in model_ids if m in test]}


def jsonable(o):
    return o.item() if isinstance(o, np.generic) else str(o)


def loguniform(rng, lo_hi):
    return float(math.exp(rng.uniform(math.log(lo_hi[0]), math.log(lo_hi[1]))))


# ------------------------------------------------------------------ colours and dye (v2)

def srgb_hex(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def hex_of(c):
    return "#" + "".join(f"{int(round(min(max(x, 0.0), 1.0) * 255)):02x}" for x in c)


def to_linear(c):
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def to_srgb(c):
    return [x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055 for x in c]


def luminance(lin):
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def jitter_srgb(rng, c, jit):
    """A counted colour with a little spread in hue, saturation and value, so not every pair of jeans is
    the same blue."""
    h, s, v = colorsys.rgb_to_hsv(*c)
    h = (h + v1.uniform(rng, [-jit["hue"], jit["hue"]])) % 1.0
    s = min(1.0, s * v1.uniform(rng, [1 - jit["saturation"], 1 + jit["saturation"]]))
    v = min(1.0, v * v1.uniform(rng, [1 - jit["value"], 1 + jit["value"]]))
    return list(colorsys.hsv_to_rgb(h, s, v))


_TEX_LUM = {}


def texture_luminance(tex_dir):
    """Mean linear luminance of a Poly Haven diffuse map."""
    if tex_dir not in _TEX_LUM:
        a = np.asarray(Image.open(next(Path(tex_dir).glob("*_diff_*.jpg"))).convert("RGB").resize((128, 128)),
                       dtype=np.float32) / 255
        lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
        _TEX_LUM[tex_dir] = float((lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).mean())
    return _TEX_LUM[tex_dir]


def color_input(mat):
    """The input that sets a material's colour: Base Color of a Principled BSDF, else Color of another shader
    (some Objaverse models use a diffuse or emission shader); None when there is none."""
    if not mat.use_nodes:
        return None
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        return bsdf.inputs["Base Color"]
    return next((n.inputs["Color"] for n in nodes if (n.type.startswith("BSDF_") or n.type == "EMISSION")
                 and "Color" in n.inputs), None)


def dye(mat, color_lin, gain, strength, detail=1.0):
    """Recolour a material in place. Base colour becomes mix(original, colour * value, strength), with
    value = 1 + detail * (luminance * gain - 1): gain scales the mean luminance to 1, so the result has the
    asked colour on average and keeps the texture's light and dark detail (fully at detail 1)."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    inp = color_input(mat)
    if inp is None:
        return
    if not inp.is_linked:
        orig = list(inp.default_value)[:3]
        inp.default_value = (*[(1 - strength) * o + strength * c for o, c in zip(orig, color_lin)], 1.0)
        return
    src = inp.links[0].from_socket
    bw = nodes.new("ShaderNodeRGBToBW")
    links.new(src, bw.inputs["Color"])
    amp = nodes.new("ShaderNodeMath")
    amp.operation = "MULTIPLY_ADD"
    amp.inputs[1].default_value = gain * detail
    amp.inputs[2].default_value = 1.0 - detail
    links.new(bw.outputs["Val"], amp.inputs[0])
    tint = nodes.new("ShaderNodeMix")
    tint.data_type, tint.blend_type = "RGBA", "MULTIPLY"
    tint.inputs["Factor"].default_value = 1.0
    links.new(amp.outputs["Value"], v1.socket(tint.inputs, "A", "RGBA"))
    v1.socket(tint.inputs, "B", "RGBA").default_value = (*color_lin, 1.0)
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = strength
    links.new(src, v1.socket(mix.inputs, "A", "RGBA"))
    links.new(v1.socket(tint.outputs, "Result", "RGBA"), v1.socket(mix.inputs, "B", "RGBA"))
    links.new(v1.socket(mix.outputs, "Result", "RGBA"), inp)


def dyed_fabric(name, tex_dir, tile_m, color_lin):
    """A Poly Haven fabric with its weave and roughness, in a given colour instead of its own."""
    mat, _ = v1.pbr_material(name, tex_dir, tile_m)
    dye(mat, color_lin, 1.0 / max(texture_luminance(tex_dir), 0.01), 1.0)
    return mat


# ------------------------------------------------------------------ clothes (v2: reid.trousers, reid.socks)

def counted_clothes(rng, look, rc, cfg, fabrics, scene):
    """Replace the trousers (style, fabric, colour) and socks of a look by the distributions in reid.trousers
    and reid.socks; v1 draws any fabric in any tint. Returns what was drawn, for site.json."""
    drawn = {}
    tc, sc = rc.get("trousers"), rc.get("socks")
    if tc:
        look["style"] = v1.choose(rng, tc["styles"])
        name = v1.choose(rng, {k: e["weight"] for k, e in tc["colours"].items()})
        e = tc["colours"][name]
        if e["srgb"] == "random":   # as v1: any fabric, pulled towards a random colour
            look["cloth"] = v1.fabric(scene, rng, cfg, list(fabrics.values()), "trousers_v2")
            drawn["trousers"] = {"colour": name}
        else:
            tex = e["fabrics"][rng.integers(len(e["fabrics"]))]
            c = jitter_srgb(rng, srgb_hex(e["srgb"]), tc["jitter"])
            look["cloth"] = dyed_fabric("trousers_v2", fabrics[tex], v1.uniform(rng, [0.25, 0.6]), to_linear(c))
            drawn["trousers"] = {"colour": name, "fabric": tex, "srgb": hex_of(c)}
        drawn["trousers"]["style"] = look["style"]
        scene.materials.append(look["cloth"])
    if sc:
        name = v1.choose(rng, {k: e["weight"] for k, e in sc["colours"].items()})
        e = sc["colours"][name]
        lin = v1.random_color(rng) if e["srgb"] == "random" else to_linear(jitter_srgb(rng, srgb_hex(e["srgb"]),
                                                                                       sc["jitter"]))
        look["sock"] = v1.plain_material("socks_v2", lin, .85)
        scene.materials.append(look["sock"])
        drawn["socks"] = {"colour": name, "srgb": hex_of(to_srgb(lin))}
    return drawn


# ------------------------------------------------------------------ shoe colour variants (v2)

_PIXELS = {}


def image_pixels(img):
    if img.name not in _PIXELS:
        a = np.empty(len(img.pixels), dtype=np.float32)
        img.pixels.foreach_get(a)
        _PIXELS[img.name] = a.reshape(img.size[1], img.size[0], -1)[..., :3]
    return _PIXELS[img.name]


def base_image(mat):
    """The image texture that feeds the base colour of a material, searched upstream; None for a plain colour."""
    inp = color_input(mat)
    todo = [lk.from_node for lk in inp.links] if inp is not None else []
    while todo:
        node = todo.pop(0)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
        todo += [lk.from_node for s in node.inputs for lk in s.links]
    return None


def surface_color(ob, n=3000):
    """Mean sRGB base colour of a shoe template: its textures sampled at the UVs of random surface points
    (a plain image mean would count the unused parts of the texture atlas)."""
    me = ob.data
    starts = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", starts)
    mat_idx = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("material_index", mat_idx)
    loops = np.random.default_rng(0).integers(len(me.loops), size=n)
    polys = np.searchsorted(starts, loops, side="right") - 1
    uv = None
    if me.uv_layers.active is not None:
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
    cols = []
    for li, pi in zip(loops, polys):
        mat = ob.material_slots[mat_idx[pi]].material if len(ob.material_slots) else None
        inp = color_input(mat) if mat is not None else None
        if inp is None:
            continue
        img = base_image(mat)
        if img is None or uv is None or img.size[0] == 0:
            cols.append(to_srgb(list(inp.default_value)[:3]))
            continue
        px = image_pixels(img)
        u, v = uv[li] % 1.0
        cols.append(px[min(int(v * px.shape[0]), px.shape[0] - 1), min(int(u * px.shape[1]), px.shape[1] - 1)])
    return [float(x) for x in np.mean(cols, axis=0)] if cols else [0.5, 0.5, 0.5]


def variant_dyes(model, base_srgb, vc):
    """Colours of variants 1..n-1 of a shoe model, fixed per model (the same variant is the same shoe on every
    site and in both splits): drawn without repeats from reid.shoe_variants.colours, skipping colours close to
    the model's own colour or to an earlier variant, so every variant looks different."""
    rng = np.random.default_rng([vc["seed"], zlib.crc32(model.encode())])
    taken, out = [base_srgb], []
    for _ in range(1, vc["per_model"]):
        free = {k: e["weight"] for k, e in vc["colours"].items()
                if k not in {o["colour"] for o in out}
                and min(math.dist(srgb_hex(e["srgb"]), t) for t in taken) >= vc["min_distance"]}
        if not free:
            break
        name = v1.choose(rng, free)
        out.append({"colour": name, "srgb": vc["colours"][name]["srgb"], "strength": v1.uniform(rng, vc["strength"])})
        taken.append(srgb_hex(out[-1]["srgb"]))
    return out


class ShoeVariants:
    """Recoloured materials per (shoe model, variant), made once and shared by every instance; variant 0 is the
    scanned or modelled shoe as it is."""

    def __init__(self, models, vc):
        self.models, self.vc, self.info, self.mats = models, vc, {}, {}

    def model_info(self, model):
        if model not in self.info:
            base = surface_color(self.models[model][0])
            self.info[model] = {"surface_srgb": hex_of(base), "dyes": variant_dyes(model, base, self.vc),
                                "gain": 1.0 / max(luminance(to_linear(base)), 0.01)}
        return self.info[model]

    def count(self, model):
        return 1 + len(self.model_info(model)["dyes"])

    def apply(self, inst, model, variant):
        if variant == 0:
            return
        info = self.model_info(model)
        d = info["dyes"][variant - 1]
        for slot in inst.material_slots:
            key = (slot.material.name, variant)
            if key not in self.mats:
                m = slot.material.copy()
                m.name = f"{slot.material.name}_v{variant}"
                dye(m, to_linear(srgb_hex(d["srgb"])), info["gain"], d["strength"], self.vc["detail"])
                self.mats[key] = m
            slot.link = "OBJECT"
            slot.material = self.mats[key]


# ------------------------------------------------------------------ identities

def site_identities(rng, rc, cfg, models, ids):
    """Identities of one site as (shoe model, person index). A shared shoe goes to a new person, a shared
    person gets a model nobody of the site wears yet; otherwise both are new."""
    n = int(rng.integers(rc["identities_per_site"][0], rc["identities_per_site"][1] + 1))
    out, n_persons = [], 0
    pick = lambda: v1.pick_model(rng, models, ids, cfg["shoes"].get("type_weights"))  # noqa: E731
    for i in range(n):
        rec = {"identity": i, "shared_shoe_with": None, "shared_person_with": None}
        if out and rng.random() < rc["share_shoe_probability"]:
            src = out[rng.integers(len(out))]
            rec.update(model=src["model"], person=n_persons, shared_shoe_with=src["identity"])
            n_persons += 1
        elif out and rng.random() < rc["share_person_probability"]:
            src = out[rng.integers(len(out))]
            rec.update(person=src["person"], shared_person_with=src["identity"])
        else:
            rec["person"] = n_persons
            n_persons += 1
        if "model" not in rec:
            worn = {o["model"] for o in out}
            for _ in range(100):
                m = pick()
                if m not in worn:
                    break
            rec["model"] = m
        out.append(rec)
    return out


def extend_identities(idents, rc, split, variants, rng_variant, rng_leg):
    """v2 factors on top of the v1 draw, each from its own random stream, so a site keeps its v1 cameras,
    passages and (where unchanged) people. Per identity:
      variant  colour variant of the shoe model (reid.shoe_variants); a shared shoe keeps its source's variant,
               and with share_shape_probability a new identity wears an earlier identity's model in another colour
      outfit, body  the person split in clothes (trousers, socks, shirt, hem) and body (skin, leg length, knee
               bend, gait); equal to the v1 person unless the leg control makes a twin: in the splits of
               reid.leg_control, with its probability a new identity copies an earlier identity's shoe and either
               its outfit (other body) or its body (other outfit)
      person   index of the (outfit, body) combination, so 'same person' keeps its v1 meaning"""
    vc, lc = rc.get("shoe_variants"), rc.get("leg_control")
    legs = bool(lc) and split in lc["splits"]
    for r in idents:
        r.update(variant=0, outfit=r["person"], body=r["person"], shared_shape_with=None, twin_of=None,
                 twin_keeps=None)
    for r in idents:
        new = r["shared_shoe_with"] is None and r["shared_person_with"] is None
        if r["shared_shoe_with"] is not None:     # the source may have changed shoe below
            src = idents[r["shared_shoe_with"]]
            r.update(model=src["model"], variant=src["variant"])
        if r["shared_person_with"] is not None:   # ... or become a twin
            src = idents[r["shared_person_with"]]
            r.update(outfit=src["outfit"], body=src["body"])
        worn = {(o["model"], o["variant"]) for o in idents[:r["identity"]]}
        if vc:
            if r["shared_shoe_with"] is None:
                free = [v for v in range(variants.count(r["model"])) if (r["model"], v) not in worn]
                r["variant"] = int(free[rng_variant.integers(len(free))]) if free else 0
            if new and r["identity"] > 0 and rng_variant.random() < vc["share_shape_probability"]:
                src = idents[rng_variant.integers(r["identity"])]
                free = [v for v in range(variants.count(src["model"])) if (src["model"], v) not in worn]
                if free:
                    r.update(model=src["model"], variant=int(free[rng_variant.integers(len(free))]),
                             shared_shape_with=src["identity"])
                    new = False
        if legs and new and r["identity"] > 0 and rng_leg.random() < lc["probability"]:
            src = idents[rng_leg.integers(r["identity"])]
            keeps = "outfit" if rng_leg.random() < 0.5 else "body"
            # the identity's own (unused) v1 person gives the part that differs
            r.update(model=src["model"], variant=src["variant"], twin_of=src["identity"], twin_keeps=keeps,
                     **({"outfit": src["outfit"]} if keeps == "outfit" else {"body": src["body"]}))
    combos = {}
    for r in idents:
        r["person"] = combos.setdefault((r["outfit"], r["body"]), len(combos))
    return idents


def person_gait(seed, wc):
    g = sw.sample_gait(np.random.default_rng(seed), wc)
    g.pop("phase")   # drawn per passage
    return g


# ------------------------------------------------------------------ cameras

def camera_setup(rng, cfg, floors, hdris):
    """Everything that is fixed for one camera of a site, as plain values."""
    lc, cc, rc = cfg["lighting"], cfg["camera"], cfg["reid"]["corridor"]
    s = {"floor": {"texture": floors[rng.integers(len(floors))].name, "tile_m": v1.uniform(rng, cfg["floor"]["tile_m"]),
                   "rotation": v1.uniform(rng, [0, math.pi])},
         "lighting": {"hdri": hdris[rng.integers(len(hdris))].name, "strength": v1.uniform(rng, lc["strength"]),
                      "rotation": v1.uniform(rng, [0, 2 * math.pi]), "sun": None}}
    if rng.random() < lc["sun_probability"]:
        s["lighting"]["sun"] = {"elevation_deg": v1.uniform(rng, lc["sun_elevation_deg"]),
                                "energy": v1.uniform(rng, lc["sun_energy"]),
                                "azimuth": v1.uniform(rng, [0, 2 * math.pi])}
    hfov = math.radians(v1.uniform(rng, cc["hfov_deg"]))
    s["camera"] = {"hfov_deg": math.degrees(hfov), "height_m": v1.uniform(rng, cc["height_m"]),
                   "pitch_deg": v1.uniform(rng, cc["pitch_deg"]), "roll_deg": v1.uniform(rng, cc["roll_deg"]),
                   "yaw_deg": math.degrees(v1.uniform(rng, [-0.3 * hfov, 0.3 * hfov])),
                   "xy": [v1.uniform(rng, [-0.2, 0.2]), v1.uniform(rng, [-0.3, 0.3])]}
    s["exposure_s"] = loguniform(rng, cfg["walk"]["exposure_s"])
    s["effects"] = sw.sequence_effects(rng, cfg["effects"])
    s["corridor"] = {"distance_m": loguniform(rng, rc["distance_m"]),
                     "crossing": bool(rng.random() < rc["crossing_probability"]),
                     "bearing_deg": math.degrees(v1.uniform(rng, [-0.25 * hfov, 0.25 * hfov]))}
    return s


def apply_role(setup, role, rcfg, rng):
    """Overwrite the role-dependent parts of a camera setup (reid.camera_roles): corridor distance and crossing,
    and exposure. The rest of the setup is drawn as before, so it stays as in v1."""
    setup["role"] = role
    setup["exposure_s"] = loguniform(rng, rcfg["exposure_s"])
    setup["corridor"]["distance_m"] = loguniform(rng, rcfg["distance_m"])
    setup["corridor"]["crossing"] = bool(rng.random() < rcfg["crossing_probability"])
    return setup


def role_gait(gait, speed):
    """The same walker at another speed: the stride cycle stretches with the square root of the speed ratio,
    so a slower walker takes shorter steps at a lower cadence."""
    return dict(gait, speed_mps=speed, cycle_s=gait["cycle_s"] * math.sqrt(gait["speed_mps"] / speed))


def cam_matrix(c):
    return bproc.math.build_transformation_mat([c["xy"][0], c["xy"][1], c["height_m"]],
                                               [math.pi / 2 - math.radians(c["pitch_deg"]),
                                                math.radians(c["roll_deg"]), math.radians(c["yaw_deg"])])


def corridor_points(cor):
    """Points of the walking corridor on the floor, kept free of distractors."""
    d, w = cor["distance_m"], 0.3
    if cor["crossing"]:
        return [(x, d + dy) for x in np.arange(-3.0, 3.01, 0.4) for dy in (-w, 0.0, w)]
    b = math.radians(cor["bearing_deg"])
    return [(r * math.sin(b), r * math.cos(b)) for r in np.arange(0.5, 4.01, 0.3)]


# ------------------------------------------------------------------ passages

def place_passage(rng, rc, cor, gait):
    """A path along the corridor: middle point and heading; the time window comes from view_window."""
    cc = rc["corridor"]
    d = max(0.5, cor["distance_m"] + v1.uniform(rng, [-cc["width_m"] / 2, cc["width_m"] / 2]))
    jitter = math.radians(rng.normal(0, cc["heading_jitter_deg"]))
    if cor["crossing"]:
        heading = float(rng.choice([0.0, math.pi])) + jitter
        mid = (v1.uniform(rng, [-0.3, 0.3]), d)
    else:
        b = math.radians(cor["bearing_deg"])
        away = math.pi / 2 - b
        heading = away + (0.0 if rng.random() < 0.5 else math.pi) + jitter
        mid = (d * math.sin(b), d * math.cos(b))
    return {"idx": 0, "heading": heading, "mid": mid, "distance_m": d,
            "gait": dict(gait, phase=float(rng.random()))}


def view_window(w, K, cam_mat, cam_xy, width, height):
    """Longest stretch of time (s from the middle of the path) in which the walker's feet are in the image
    and the walker is at least 0.5 m from the camera."""
    ts = np.arange(-4.0, 4.0, 1 / 30)
    ok = []
    for t in ts:
        x, y = sw.body_center(w, t)
        p = sw.project(K, cam_mat, (x, y, 0.03))
        ok.append(math.hypot(x - cam_xy[0], y - cam_xy[1]) >= 0.5 and p is not None
                  and 0.05 * width < p[0] < 0.95 * width and 0 < p[1] < height)
    best, start = (0.0, 0.0), None
    for i, good in enumerate(ok + [False]):
        if good and start is None:
            start = i
        elif not good and start is not None:
            if ts[i - 1] - ts[start] > best[1] - best[0]:
                best = (float(ts[start]), float(ts[i - 1]))
            start = None
    return best


def frame_times(rng, window, k):
    """k times spread over the window, each jittered within its own slot."""
    lo, hi = window
    step = (hi - lo) / k
    return sorted(lo + (i + 0.5 + v1.uniform(rng, [-0.3, 0.3])) * step for i in range(k))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("output_dir")
    ap.add_argument("--split", choices=sorted(SPLITS), required=True)
    ap.add_argument("--first-site", type=int, default=0)
    ap.add_argument("--num-sites", type=int, default=1)
    ap.add_argument("--variants-only", action="store_true",
                    help="only make the colour variants of every shoe model (both splits), write variants.json, stop")
    args = ap.parse_args()

    cfg = sw.load_config(args.config)
    wc, rc = cfg["walk"], cfg["reid"]
    paths.require_data_root()
    out = paths.data_path(args.output_dir, paths.RENDERS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    bproc.init()
    bproc.renderer.set_max_amount_of_samples(cfg["render"]["samples"])
    bproc.renderer.set_noise_threshold(cfg["render"]["noise_threshold"])
    bproc.renderer.enable_segmentation_output(map_by=["instance", "category_id", "name"],
                                              default_values={"category_id": 0})
    width, height = cfg["resolution"]

    # assets, as scene_walk.main
    types = {}
    if cfg["shoes"].get("types"):
        with open(v1.repo_path(cfg["shoes"]["types"])) as f:
            types = {r["id"]: r for r in csv.DictReader(f)}
    models = v1.load_shoe_models(cfg["shoes"]["dirs"], set(cfg["shoes"].get("flip_toe", [])), types,
                                 cfg["shoes"].get("objaverse_length_m", 0.27), set(cfg["shoes"].get("exclude", [])))
    split = split_models(sorted(models), rc)
    ids = split[args.split]
    (out / "models.json").write_text(json.dumps(split, indent=1))
    sample = {}
    for left, right in models.values():
        for t in (left, right):
            co = v1.vertices(t)
            sample[t.name] = co[np.random.default_rng(0).choice(len(co), min(800, len(co)), replace=False)]
    floors = sorted(p for p in v1.repo_path(cfg["floor"]["dir"]).iterdir() if p.is_dir())
    floor_dirs = {p.name: p for p in floors}
    fabrics = sorted(p for p in v1.repo_path("assets/fabrics").iterdir() if p.is_dir())
    fabric_by_name = {p.name: p for p in fabrics}
    variants = ShoeVariants(models, rc["shoe_variants"]) if rc.get("shoe_variants") else None
    v2 = any(rc.get(k) for k in ("shoe_variants", "leg_control", "trousers", "socks"))
    if args.variants_only:   # a check before a long render: every model's variants, made for real
        for m in sorted(models):
            for v in range(1, variants.count(m)):
                inst = models[m][0].copy()
                variants.apply(inst, m, v)
                bpy.data.objects.remove(inst, do_unlink=True)
        (out / "variants.json").write_text(json.dumps({m: variants.model_info(m) for m in sorted(models)}, indent=1))
        print(f"variants of {len(models)} models written", flush=True)
        return
    hdris = sorted(v1.repo_path(cfg["lighting"]["dir"]).glob("*.hdr"))
    hdri_files = {p.name: p for p in hdris}
    distractor_models = {}
    if cfg["distractors"]["enabled"]:
        distractor_models = load_distractor_models(v1.repo_path(cfg["distractors"]["dir"]),
                                                   [c for c in cfg["distractors"]["category_weights"] if c != "leaf"],
                                                   cfg["distractors"].get("max_faces", 80000),
                                                   set(cfg["distractors"].get("exclude", [])))
    bpy.ops.mesh.primitive_plane_add(size=v1.FLOOR_SIZE_M, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "floor"
    floor["category_id"] = 0
    floor_mats = {}
    sun = bproc.types.Light()
    sun.set_type("SUN")

    sc = SPLITS[args.split]
    t0, n_done = time.time(), 0
    for site in range(args.first_site, args.first_site + args.num_sites):
        sd = out / f"site_{site:05d}"
        if (sd / "site.json").exists():
            continue
        for sub in ("images", "labels", "labels_pair"):
            (sd / sub).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng([cfg["seed"], sc, site])
        idents = site_identities(rng, rc, cfg, models, ids)
        if v2:
            extend_identities(idents, rc, args.split, variants, np.random.default_rng([cfg["seed"], sc, site, 31]),
                              np.random.default_rng([cfg["seed"], sc, site, 32]))
        body = lambda r: r.get("body", r["person"])      # noqa: E731
        outfit = lambda r: r.get("outfit", r["person"])  # noqa: E731
        gaits = {b: person_gait([cfg["seed"], sc, site, b, 77], wc) for b in sorted({body(r) for r in idents})}
        meta = {"split": args.split, "site": site, "git_commit": v1.git_commit(), "identities": idents,
                "persons": {}, "cameras": {}, "passages": []}
        rows = []
        roles = rc.get("camera_roles")
        near = CAMS[int(np.random.default_rng([cfg["seed"], sc, site, 41]).integers(len(CAMS)))] if roles else None
        for ci, cam in enumerate(CAMS):
            setup = camera_setup(np.random.default_rng([cfg["seed"], sc, site, 10 + ci]), cfg, floors, hdris)
            role = None
            if roles:
                role = "near" if cam == near else "walk_by"
                apply_role(setup, role, roles[role], np.random.default_rng([cfg["seed"], sc, site, 10 + ci, 42]))
            meta["cameras"][cam] = setup
            # floor, light and camera of this camera
            fl = setup["floor"]
            if fl["texture"] not in floor_mats:
                floor_mats[fl["texture"]] = v1.pbr_material(f"floor_{fl['texture']}", floor_dirs[fl["texture"]], 1.0)
            mat, mapping = floor_mats[fl["texture"]]
            mapping.inputs["Scale"].default_value = (1 / fl["tile_m"],) * 3
            mapping.inputs["Rotation"].default_value = (0, 0, fl["rotation"])
            floor.data.materials.clear()
            floor.data.materials.append(mat)
            li = setup["lighting"]
            bproc.world.set_world_background_hdr_img(str(hdri_files[li["hdri"]]), strength=li["strength"],
                                                     rotation_euler=[0, 0, li["rotation"]])
            if li["sun"]:
                sun.set_energy(li["sun"]["energy"])
                sun.set_rotation_euler([math.pi / 2 - math.radians(li["sun"]["elevation_deg"]), 0, li["sun"]["azimuth"]])
            else:
                sun.set_energy(0)
            c = setup["camera"]
            bproc.camera.set_intrinsics_from_blender_params(lens=math.radians(c["hfov_deg"]), image_width=width,
                                                            image_height=height, clip_start=0.005, lens_unit="FOV")
            cam_mat = cam_matrix(c)
            K = bproc.camera.get_intrinsics_as_K_matrix()
            # static distractors, kept off the corridor, the same for every passage at this camera
            cam_scene = v1.Scene()
            setup["distractors"] = []
            if cfg["distractors"]["enabled"]:
                setup["distractors"] = add_asset_distractors(
                    cam_scene, np.random.default_rng([cfg["seed"], sc, site, 20 + ci]), cfg, distractor_models,
                    math.radians(c["hfov_deg"]), corridor_points(setup["corridor"]), v1.plain_material)
            fx, exposure = setup["effects"], setup["exposure_s"]

            for ident in idents:
                for p in range(rc["passages_per_camera"]):
                    prng = np.random.default_rng([cfg["seed"], sc, site, ci, ident["identity"], p])
                    noise_rng = np.random.default_rng([cfg["seed"], sc, site, ci, ident["identity"], p, 3])
                    gait = gaits[body(ident)]
                    if role and roles[role].get("speed_mps"):
                        gait = role_gait(gait, v1.uniform(np.random.default_rng(
                            [cfg["seed"], sc, site, ci, ident["identity"], p, 43]), roles[role]["speed_mps"]))
                    for _ in range(30):
                        w = place_passage(prng, rc, setup["corridor"], gait)
                        window = view_window(w, K, cam_mat, c["xy"], width, height)
                        if window[1] - window[0] >= rc["min_window_s"]:
                            break
                    times = frame_times(prng, window, rc["frames_per_passage"])
                    pass_scene = v1.Scene()
                    w["templates"] = dict(zip(("L", "R"), models[ident["model"]]))
                    w["look"] = sw.walker_look(np.random.default_rng([cfg["seed"], sc, site, outfit(ident), 1701]),
                                               pass_scene, cfg, fabrics, 0)
                    if body(ident) != outfit(ident):   # leg-control twin: clothes of one person, body of another
                        lb = sw.walker_look(np.random.default_rng([cfg["seed"], sc, site, body(ident), 1701]),
                                            pass_scene, cfg, fabrics, 0)
                        w["look"].update(skin=lb["skin"], hip_h=lb["hip_h"])
                        w["look"]["params"]["knee_bend_m"] = lb["params"]["knee_bend_m"]
                    drawn = counted_clothes(np.random.default_rng([cfg["seed"], sc, site, outfit(ident), 1703]),
                                            w["look"], rc, cfg, fabric_by_name, pass_scene)
                    person = {"style": w["look"]["style"],
                              "gait": {k: round(v, 3) for k, v in gaits[body(ident)].items()}}
                    if v2:
                        person.update(outfit=outfit(ident), body=body(ident), **drawn)
                    meta["persons"].setdefault(str(ident["person"]), person)
                    w["shoes"] = {}
                    for side in ("L", "R"):
                        inst = w["templates"][side].copy()   # shares mesh and materials with the template
                        inst.name = f"shoe_{side}"
                        bpy.context.scene.collection.objects.link(inst)
                        inst.hide_render = False
                        inst["category_id"] = v1.SHOE_CATEGORY
                        if variants is not None:
                            variants.apply(inst, ident["model"], ident["variant"])
                        pass_scene.objects.append(inst)
                        w["shoes"][side] = {"name": inst.name, "object": inst, "template": w["templates"][side],
                                            "side": side}
                    meta["passages"].append({"camera": cam, "role": role, "identity": ident["identity"], "passage": p,
                                             "speed_mps": round(w["gait"]["speed_mps"], 3),
                                             "heading_deg": round(math.degrees(w["heading"]), 1),
                                             "mid": [round(v, 3) for v in w["mid"]],
                                             "distance_m": round(w["distance_m"], 2),
                                             "phase": round(w["gait"]["phase"], 3),
                                             "window_s": [round(v, 3) for v in window],
                                             "times_s": [round(v, 3) for v in times]})
                    frame_objects = []
                    for k, t in enumerate(times):
                        stem = f"{cam}_id{ident['identity']:02d}_p{p}_f{k}"
                        feet = sw.walker_feet(w, t)
                        before, after = sw.walker_feet(w, t - exposure / 2), sw.walker_feet(w, t + exposure / 2)
                        states = {}
                        for side in ("L", "R"):
                            w["shoes"][side]["object"].matrix_world = feet[side][0]
                            states[side] = {"swing": feet[side][1], "p0": before[side][0] @ Vector((0, 0, 0.04)),
                                            "p1": after[side][0] @ Vector((0, 0, 0.04))}
                        w["frame_names"] = sw.build_walker_frame(w, feet, t, frame_objects)
                        bproc.utility.reset_keyframes()
                        bproc.camera.add_camera_pose(cam_mat, frame=0)
                        for i, ob in enumerate(o for o in bpy.context.scene.objects if o.type == "MESH"):
                            ob.pass_index = i + 1
                        data = bproc.renderer.render()
                        cam2world = np.array(bproc.camera.get_camera_pose(frame=0))
                        inst_map = data["instance_segmaps"][0]
                        by_name = {a["name"]: a["idx"] for a in data["instance_attribute_maps"][0]}

                        # motion blur from the real motion, as scene_walk: body with the walking speed,
                        # each shoe along its own projected path during the exposure
                        img = data["colors"][0].astype(np.float32)
                        hip = lambda tt: Vector((*sw.body_center(w, tt), 0.45))  # noqa: E731
                        body_px, body_ang = sw.image_motion(K, cam2world, hip(t - exposure / 2), hip(t + exposure / 2))
                        img = sw.smear(img, np.isin(inst_map, [by_name[n] for n in w["frame_names"] if n in by_name]),
                                       body_px, body_ang)
                        blur = {}
                        for side in ("L", "R"):
                            name = w["shoes"][side]["name"]
                            blur[side] = sw.image_motion(K, cam2world, states[side]["p0"], states[side]["p1"])
                            if name in by_name:
                                img = sw.smear(img, inst_map == by_name[name], *blur[side])
                        rgb = sw.apply_sequence_effects(img, fx, noise_rng)
                        Image.fromarray(rgb).save(sd / "images" / f"{stem}.jpg", quality=fx["jpeg_quality"])

                        lines, pair, shoe_rows = [], None, []
                        lab = cfg["labels"]
                        for side in ("L", "R"):
                            sh = w["shoes"][side]
                            idx = by_name.get(sh["name"])
                            ys, xs = np.nonzero(inst_map == idx) if idx is not None else (np.array([]), np.array([]))
                            in_image, trunc, view, az, dist = v1.shoe_geometry(sh, cam2world, K, width, height, sample)
                            px, ang = blur[side]
                            r = {"side": side, "visible_px": int(len(xs)), "truncation": round(trunc, 3),
                                 "occlusion": round(max(0.0, 1 - len(xs) / in_image), 3) if in_image else 1.0,
                                 "view": view, "azimuth_deg": round(az, 1) if az is not None else None,
                                 "distance_m": round(dist, 2), "motion_px": px, "swing": states[side]["swing"],
                                 "labeled": False}
                            if len(xs) >= lab["min_visible_px"]:
                                x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                                if px > 1:   # as pilot 9: the smear of a moving shoe is part of the shoe
                                    ex, ey = int(round(abs(math.cos(ang)) * px / 2)), int(round(abs(math.sin(ang)) * px / 2))
                                    x1, x2 = max(0, x1 - ex), min(width, x2 + ex)
                                    y1, y2 = max(0, y1 - ey), min(height, y2 + ey)
                                if x2 - x1 >= lab["min_box_px"] and y2 - y1 >= lab["min_box_px"]:
                                    lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                                                 f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
                                    r.update({"labeled": True, "box_px": [int(x1), int(y1), int(x2), int(y2)]})
                                    pair = [x1, y1, x2, y2] if pair is None else \
                                        [min(pair[0], x1), min(pair[1], y1), max(pair[2], x2), max(pair[3], y2)]
                            shoe_rows.append(r)
                        (sd / "labels" / f"{stem}.txt").write_text("".join(x + "\n" for x in lines))
                        pair_line = "" if pair is None else (
                            f"0 {(pair[0] + pair[2]) / 2 / width:.6f} {(pair[1] + pair[3]) / 2 / height:.6f} "
                            f"{(pair[2] - pair[0]) / width:.6f} {(pair[3] - pair[1]) / height:.6f}\n")
                        (sd / "labels_pair" / f"{stem}.txt").write_text(pair_line)
                        rows.append({"image": stem, "camera": cam, "role": role, "identity": ident["identity"], "passage": p,
                                     "frame": k, "t_s": round(t, 3),
                                     "pair_box_px": None if pair is None else [int(v) for v in pair],
                                     "shoes": shoe_rows})
                        sw.clear_objects(frame_objects)
                    pass_scene.clear()
            cam_scene.clear()
        if variants is not None:
            meta["shoe_variants"] = {m: variants.model_info(m) for m in sorted({r["model"] for r in idents})}
        (sd / "frames.jsonl").write_text("".join(json.dumps(r, default=jsonable) + "\n" for r in rows))
        (sd / "site.json").write_text(json.dumps(meta, indent=1, default=jsonable))
        n_done += 1
        n_pass = len(meta["passages"])
        print(f"site {site}: {len(idents)} identities, {n_pass} passages, {len(rows)} images | "
              f"{n_done}/{args.num_sites} ({(time.time() - t0) / n_done:.0f} s/site)", flush=True)


if __name__ == "__main__":
    main()
