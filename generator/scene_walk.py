import blenderproc as bproc  # must be the first import

"""Walking sequences for research question 4 (following shoes over time).

Same world as generator v1 / pilot 9 (floors, HDRIs, shoes, articulated people, distractors, camera,
image effects), but instead of one frozen pose per person every person walks through a fixed camera
for a few seconds with a gait cycle: heel strike, roll-off, heel off, toe-off, swing. Every shoe keeps
one identity for the whole sequence, which is the label that real video lacks.

Per sequence (renders/<out>/seq_<index>/):
  images/<frame>.jpg        render after motion blur and camera effects
  labels/<frame>.txt        YOLO boxes per shoe (as v1)
  labels_pair/<frame>.txt   YOLO boxes per walker: the union of that walker's shoe boxes
  gt/gt.txt, gt/gt_pair.txt MOTChallenge rows: frame (1-based), id, x, y, w, h, 1, 1, visibility
  meta/frames.jsonl         per frame and shoe: visible px, occlusion, truncation, swing, motion px
  meta/sequence.json        every sampled factor; written last, so its presence marks the sequence done

The generator of pilot 9 (scene_v1.py, tag generator-final) is not changed: its functions are
imported. Motion blur is the 2D physical blur of pilot 9, but with the real motion of each part in
this frame instead of sampled speeds: the body smears with the walking speed, a planted shoe stays
sharp, a swinging shoe smears along its own projected motion. Moving bicycles are not animated here.

Each sequence is seeded by (seed, sequence index), so any range renders the same frames.

    bproc generator/scene_walk.py configs/walk_v1.yaml walk_v1 --first-seq 0 --num-seqs 5
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
import yaml
from mathutils import Vector
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))
sys.path.insert(0, str(REPO))
import paths  # noqa: E402
import scene_v1 as v1  # noqa: E402
from distractor_models import add_asset_distractors, add_occluders, load_distractor_models  # noqa: E402
from people_geometry import build_person  # noqa: E402


def load_config(path):
    """A walk config names a v1 config as `base`; its own top-level sections replace the base's
    keys one level deep (e.g. `effects: {person_motion_blur: ...}` replaces only that key)."""
    cfg = yaml.safe_load(open(path))
    base = yaml.safe_load(open(v1.repo_path(cfg.pop("base"))))
    for key, val in cfg.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict) and key != "walk":
            base[key].update(val)
        else:
            base[key] = val
    return base


# ------------------------------------------------------------------ gait

def sample_gait(rng, wc):
    speed = v1.uniform(rng, wc["speed_mps"])
    steps_per_s = v1.uniform(rng, wc["cadence_steps_per_s"])
    return {
        "speed_mps": speed,
        "cycle_s": 2.0 / steps_per_s,                    # one stride = two steps
        "stance_frac": v1.uniform(rng, wc["stance_fraction"]),
        "toe_off_deg": v1.uniform(rng, wc["toe_off_deg"]),
        "strike_deg": v1.uniform(rng, wc["heel_strike_deg"]),
        "lift_m": v1.uniform(rng, wc["swing_lift_m"]),
        "gap_m": v1.uniform(rng, wc["foot_gap_m"]),
        "phase": float(rng.random()),
        "heel_strike_frac": 0.08,                        # of the cycle: toes come down after heel strike
        "heel_off_frac": 0.2,                            # of the cycle: heel rises before toe-off
    }


def foot_state(t, g, offset):
    """Position along the path (m, relative to the body at t = 0), lift (m), pitch (rad), pivot and
    swing flag of one foot at time t. offset 0 or 0.5: the two feet are half a cycle apart.
    During stance the foot stands still; during swing it travels one stride with a smooth start
    and stop. Positive pitch around the toe lifts the heel, negative pitch around the heel lifts
    the toe (v1.foot_matrix); both are continuous at the stance/swing boundaries."""
    T, st = g["cycle_s"], g["stance_frac"]
    stride = g["speed_mps"] * T
    u_abs = t / T + g["phase"] + offset
    k = math.floor(u_abs)
    u = u_abs - k
    # the foot is under the body at mid-stance, so the body moves at the walking speed on average
    land = k * stride + stride * (st / 2 - g["phase"] - offset)
    toe_off, strike = math.radians(g["toe_off_deg"]), math.radians(g["strike_deg"])
    if u < st:
        if u < g["heel_strike_frac"]:
            return land, 0.0, strike * (1 - u / g["heel_strike_frac"]), "heel", False
        if u > st - g["heel_off_frac"]:
            return land, 0.0, toe_off * (u - (st - g["heel_off_frac"])) / g["heel_off_frac"], "toe", False
        return land, 0.0, 0.0, "toe", False
    s = (u - st) / (1 - st)
    x = land + stride * s * s * (3 - 2 * s)
    lift = g["lift_m"] * math.sin(math.pi * s)
    if s < 0.5:
        return x, lift, toe_off * (1 - s / 0.5), "toe", True
    return x, lift, strike * (s - 0.5) / 0.5, "heel", True


def walker_feet(w, t):
    """World matrices of the left and right foot of walker w at time t (seconds from the middle of
    the sequence), plus the swing flags."""
    g = w["gait"]
    fwd = Vector((math.cos(w["heading"]), math.sin(w["heading"]), 0))
    lat = Vector((-math.sin(w["heading"]), math.cos(w["heading"]), 0))
    origin = Vector((w["mid"][0], w["mid"][1], 0))
    out = {}
    for side, offset, sign in (("L", 0.0, 1), ("R", 0.5, -1)):
        x, lift, pitch, pivot, swing = foot_state(t, g, offset)
        pos = origin + fwd * x + lat * (sign * g["gap_m"])
        tmpl = w["templates"][side]
        out[side] = (v1.foot_matrix(pos, w["heading"], tmpl["dims"][0], pitch, pivot, lift), swing)
    return out


def body_center(w, t):
    h = w["heading"]
    return (w["mid"][0] + math.cos(h) * w["gait"]["speed_mps"] * t,
            w["mid"][1] + math.sin(h) * w["gait"]["speed_mps"] * t)


# ------------------------------------------------------------------ people

def walker_look(rng, scene, cfg, fabrics, idx):
    """Clothes, skin and body proportions of one walker, fixed for the whole sequence (the per-frame
    geometry is rebuilt from these). Mirrors the articulated branch of v1.add_legs."""
    style = v1.choose(rng, cfg["legs"]["styles"])
    cloth = v1.fabric(scene, rng, cfg, fabrics, f"trousers_{idx}")
    skin = v1.plain_material(f"skin_{idx}", v1.SKIN_TONES[rng.integers(len(v1.SKIN_TONES))], 0.5)
    shirt = v1.fabric(scene, rng, cfg, fabrics, f"shirt_{idx}")
    detail = cfg["legs"]["articulated"]
    params = {}
    for name in ("knee_bend_m", "hem_overlap_m", "fold_amplitude_m", "fold_phase_rad", "sock_height_m"):
        f = detail[name]
        params[name] = (v1.uniform(rng, f["range"]) if f["randomize"] else f["fixed"]) if f["enabled"] else 0.0
    params["rounded_torso"] = detail["rounded_torso"]
    params["upper_body"] = detail["upper_body"]
    sock_color = v1.random_color(rng) if detail["sock_color"] == "random" else detail["sock_color"]
    sock = v1.plain_material(f"socks_{idx}", sock_color, .85)
    scene.materials += [cloth, skin, shirt, sock]
    return {"style": style, "cloth": cloth, "skin": skin, "shirt": shirt, "sock": sock, "params": params,
            "hip_h": v1.uniform(rng, [0.8, 0.95]), "bare": cfg["legs"].get("bare_feet", False)}


def build_walker_frame(w, feet, t, frame_objects):
    """Legs, pelvis, torso etc. of walker w for one frame; the objects go to frame_objects and their
    names are returned (for the motion blur of this walker)."""
    look = w["look"]
    names = []

    def track(ob, mat=None):
        ob["category_id"] = 0
        frame_objects.append(ob)
        names.append(ob.name)
        return ob

    feet_spec = []
    for side in ("L", "R"):
        tmpl = w["templates"][side]
        shoe_type = tmpl.get("shoe_type", "closed") if look["bare"] else "closed"
        feet_spec.append((feet[side][0], tmpl["dims"], side, shoe_type,
                          (tmpl.get("footbed_m", 0.0), tmpl.get("footbed_ball_m", tmpl.get("footbed_m", 0.0)))))
    build_person(feet_spec, body_center(w, t), w["heading"], look["hip_h"], w["idx"], look["style"],
                 look["cloth"], look["skin"], look["shirt"], look["sock"], track, look["params"])
    return names


def clear_objects(objects):
    for ob in objects:
        data = ob.data if ob.type == "MESH" and ob.data.users == 1 else None
        bpy.data.objects.remove(ob, do_unlink=True)
        if data is not None:
            bpy.data.meshes.remove(data)
    objects.clear()


def place_walkers(rng, wc, hfov, duration, model_ids, models, cfg):
    """Paths through the view that never bring two walkers closer than 0.6 m, nor a walker closer than
    0.45 m to the camera (a walker heading at the camera would otherwise walk through it)."""
    n = int(rng.choice(len(wc["walkers_weights"]), p=np.array(wc["walkers_weights"]) / sum(wc["walkers_weights"]))) + 1
    walkers = []
    times = np.linspace(-duration / 2, duration / 2, 9)
    for idx in range(n):
        for _ in range(50):
            lo, hi = wc["distance_m"]
            d = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            if rng.random() < wc["crossing_probability"]:
                heading = float(rng.choice([0.0, math.pi]) + math.radians(rng.normal(0, wc["crossing_jitter_deg"])))
                half = d * math.tan(hfov / 2)
                mid = (v1.uniform(rng, [-0.8 * half, 0.8 * half]), d)
            else:
                heading = v1.uniform(rng, [0, 2 * math.pi])
                b = v1.uniform(rng, [-hfov / 2 * 0.8, hfov / 2 * 0.8])
                mid = (d * math.sin(b), d * math.cos(b))
            w = {"idx": idx, "heading": heading, "mid": mid, "distance_m": d, "gait": sample_gait(rng, wc)}
            if all(math.dist(body_center(w, t), body_center(o, t)) > 0.6 for o in walkers for t in times) \
                    and all(math.hypot(*body_center(w, t)) > 0.45 for t in times):
                break
        mid_id = v1.pick_model(rng, models, model_ids, cfg["shoes"].get("type_weights"))
        w["model"] = mid_id
        w["templates"] = dict(zip(("L", "R"), models[mid_id]))
        walkers.append(w)
    return walkers


# ------------------------------------------------------------------ projection and blur

def project(K, cam2world, p):
    cam = np.linalg.inv(cam2world) @ np.array([p[0], p[1], p[2], 1.0])
    z = -cam[2]
    if z <= 1e-3:
        return None
    return np.array([K[0, 0] * cam[0] / z + K[0, 2], K[1, 1] * -cam[1] / z + K[1, 2]])


def image_motion(K, cam2world, p0, p1):
    """Length (px) and angle (rad) of the image motion between two world points."""
    a, b = project(K, cam2world, p0), project(K, cam2world, p1)
    if a is None or b is None:
        return 0, 0.0
    d = b - a
    return int(round(float(np.hypot(*d)))), float(math.atan2(d[1], d[0]))


def smear(img, mask, length, angle):
    """Premultiplied 'over' composite of a moving region, as v1.person_motion_blur."""
    if length <= 1 or not mask.any():
        return img
    soft = v1.directional_blur(mask[..., None].astype(np.float32), length, angle)[..., 0]
    moving = v1.directional_blur(img * mask[..., None], length, angle)
    return moving + img * (1 - soft[..., None])


def sequence_effects(rng, ec):
    """Camera properties that do not change within a sequence: defocus, desaturation, noise level,
    JPEG quality (v1.apply_effects draws them per image)."""
    fx = {"noise_sigma": v1.uniform(rng, ec["noise_sigma"]),
          "jpeg_quality": int(rng.integers(ec["jpeg_quality"][0], ec["jpeg_quality"][1] + 1))}
    if ec.get("defocus_sigma"):
        fx["defocus_sigma"] = v1.uniform(rng, ec["defocus_sigma"])
    if ec.get("desaturate"):
        fx["desaturate"] = v1.uniform(rng, ec["desaturate"])
    return fx


def apply_sequence_effects(img, fx, rng):
    if "defocus_sigma" in fx:
        img = np.asarray(Image.fromarray(img.clip(0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(fx["defocus_sigma"])), dtype=np.float32)
    if "desaturate" in fx:
        gray = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        img = img * (1 - fx["desaturate"]) + gray[..., None] * fx["desaturate"]
    img = img + rng.normal(0, fx["noise_sigma"], img.shape)   # fresh noise every frame
    return img.clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("output_dir")
    ap.add_argument("--first-seq", type=int, default=0)
    ap.add_argument("--num-seqs", type=int, default=1)
    args = ap.parse_args()

    cfg = load_config(args.config)
    wc = cfg["walk"]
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

    # assets, as v1.main
    import csv
    types = {}
    if cfg["shoes"].get("types"):
        with open(v1.repo_path(cfg["shoes"]["types"])) as f:
            types = {r["id"]: r for r in csv.DictReader(f)}
    models = v1.load_shoe_models(cfg["shoes"]["dirs"], set(cfg["shoes"].get("flip_toe", [])), types,
                                 cfg["shoes"].get("objaverse_length_m", 0.27), set(cfg["shoes"].get("exclude", [])))
    model_ids = sorted(models)
    sample = {}
    for left, right in models.values():
        for t in (left, right):
            co = v1.vertices(t)
            sample[t.name] = co[np.random.default_rng(0).choice(len(co), min(800, len(co)), replace=False)]
    floors = sorted(p for p in v1.repo_path(cfg["floor"]["dir"]).iterdir() if p.is_dir())
    fabrics = sorted(p for p in v1.repo_path("assets/fabrics").iterdir() if p.is_dir())
    hdris = sorted(v1.repo_path(cfg["lighting"]["dir"]).glob("*.hdr"))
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

    fps = wc["fps"]
    pm = cfg["effects"]["person_motion_blur"]
    scene = v1.Scene()
    t0 = time.time()
    for s in range(args.first_seq, args.first_seq + args.num_seqs):
        sd = out / f"seq_{s:05d}"
        if (sd / "meta" / "sequence.json").exists():
            continue
        for sub in ("images", "labels", "labels_pair", "gt", "meta"):
            (sd / sub).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng([cfg["seed"], s])
        look_rng = np.random.default_rng([cfg["seed"], s, 1701])
        noise_rng = np.random.default_rng([cfg["seed"], s, 3])
        meta = {"sequence": s, "fps": fps, "git_commit": v1.git_commit()}

        # floor and lighting, as v1
        tex, tile = floors[rng.integers(len(floors))], v1.uniform(rng, cfg["floor"]["tile_m"])
        if tex.name not in floor_mats:
            floor_mats[tex.name] = v1.pbr_material(f"floor_{tex.name}", tex, 1.0)
        mat, mapping = floor_mats[tex.name]
        mapping.inputs["Scale"].default_value = (1 / tile,) * 3
        mapping.inputs["Rotation"].default_value = (0, 0, v1.uniform(rng, [0, math.pi]))
        floor.data.materials.clear()
        floor.data.materials.append(mat)
        lc = cfg["lighting"]
        hdri, strength = hdris[rng.integers(len(hdris))], v1.uniform(rng, lc["strength"])
        bproc.world.set_world_background_hdr_img(str(hdri), strength=strength,
                                                 rotation_euler=[0, 0, v1.uniform(rng, [0, 2 * math.pi])])
        sun_info = None
        if rng.random() < lc["sun_probability"]:
            elev = math.radians(v1.uniform(rng, lc["sun_elevation_deg"]))
            energy = v1.uniform(rng, lc["sun_energy"])
            sun.set_energy(energy)
            sun.set_rotation_euler([math.pi / 2 - elev, 0, v1.uniform(rng, [0, 2 * math.pi])])
            sun_info = {"elevation_deg": round(math.degrees(elev), 1), "energy": round(energy, 2)}
        else:
            sun.set_energy(0)
        meta["floor"] = {"texture": tex.name, "tile_m": round(tile, 2)}
        meta["lighting"] = {"hdri": hdri.stem, "strength": round(strength, 2), "sun": sun_info}

        # camera: one fixed pose per sequence
        cc = cfg["camera"]
        hfov = math.radians(v1.uniform(rng, cc["hfov_deg"]))
        bproc.camera.set_intrinsics_from_blender_params(lens=hfov, image_width=width, image_height=height,
                                                        clip_start=0.005, lens_unit="FOV")
        h, pitch, roll = v1.uniform(rng, cc["height_m"]), v1.uniform(rng, cc["pitch_deg"]), v1.uniform(rng, cc["roll_deg"])
        yaw = v1.uniform(rng, [-0.3 * hfov, 0.3 * hfov])
        xy = (v1.uniform(rng, [-0.2, 0.2]), v1.uniform(rng, [-0.3, 0.3]))
        cam_mat = bproc.math.build_transformation_mat([xy[0], xy[1], h], [math.pi / 2 - math.radians(pitch),
                                                                          math.radians(roll), yaw])
        meta["camera"] = {"height_m": round(h, 3), "pitch_deg": round(pitch, 1), "roll_deg": round(roll, 1),
                          "yaw_deg": round(math.degrees(yaw), 1), "hfov_deg": round(math.degrees(hfov), 1)}
        lo, hi = wc["exposure_s"]
        exposure = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        meta["exposure_s"] = round(exposure, 4)

        # walkers, their shoes (one object per shoe for the whole sequence) and their looks
        duration = v1.uniform(rng, wc["duration_s"])
        n_frames = int(round(duration * fps))
        walkers = place_walkers(rng, wc, hfov, duration, model_ids, models, cfg)
        shoes = []
        for w in walkers:
            w["look"] = walker_look(look_rng, scene, cfg, fabrics, w["idx"])
            w["shoes"] = {}
            for side in ("L", "R"):
                inst = w["templates"][side].copy()
                inst.name = f"shoe_{w['idx']}_{side}"
                bpy.context.scene.collection.objects.link(inst)
                inst.hide_render = False
                inst["category_id"] = v1.SHOE_CATEGORY
                scene.objects.append(inst)
                rec = {"name": inst.name, "object": inst, "template": w["templates"][side], "walker": w["idx"],
                       "side": side, "track_id": 2 * w["idx"] + (1 if side == "L" else 2)}
                w["shoes"][side] = rec
                shoes.append(rec)
            for side, (m, _) in walker_feet(w, 0.0).items():   # mid-sequence pose for occluder placement
                w["shoes"][side]["object"].matrix_world = m
        # static extras, as v1: loose pairs and distractors kept off the walking paths
        path_points = [body_center(w, t) for w in walkers for t in np.linspace(-duration / 2, duration / 2, 12)]
        taken = list(path_points)
        lp = cfg["shoes"].get("loose", {})
        if lp.get("probability", 0) > 0 and rng.random() < lp["probability"]:
            for k in range(int(rng.integers(lp["count"][0], lp["count"][1] + 1))):
                for _ in range(30):
                    d = float(math.exp(rng.uniform(math.log(lp["distance_m"][0]), math.log(lp["distance_m"][1]))))
                    b = v1.uniform(rng, [-hfov / 2, hfov / 2])
                    pos = (d * math.sin(b), d * math.cos(b))
                    if all(math.dist(pos, c) > 0.5 for c in taken):
                        break
                taken.append(pos)
                for i, rec in enumerate(v1.place_loose_pair(rng, cfg, models, model_ids, pos, k, scene)):
                    rec.update({"walker": None, "track_id": 1000 + 2 * k + i})
                    shoes.append(rec)
        meta["distractors"] = []
        if cfg["distractors"]["enabled"]:
            meta["distractors"] = add_asset_distractors(scene, rng, cfg, distractor_models, hfov, taken,
                                                        v1.plain_material)
            oc = cfg["distractors"].get("occluders", {})
            if oc.get("probability", 0) > 0 and rng.random() < oc["probability"]:
                worn = [r for r in shoes if r["walker"] is not None]
                meta["distractors"] += add_occluders(scene, rng, cfg, distractor_models, worn, v1.plain_material)
        fx = sequence_effects(rng, cfg["effects"])
        meta["effects"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in fx.items()}
        meta["walkers"] = [{"idx": w["idx"], "model": w["model"], "heading_deg": round(math.degrees(w["heading"]), 1),
                            "mid": [round(c, 3) for c in w["mid"]], "distance_m": round(w["distance_m"], 2),
                            "style": w["look"]["style"],
                            "gait": {k: round(v, 3) for k, v in w["gait"].items()}} for w in walkers]
        meta["duration_s"] = round(duration, 3)
        meta["frames"] = n_frames

        gt, gt_pair, frame_rows = [], [], []
        frame_objects = []
        for f in range(n_frames):
            t = f / fps - duration / 2
            states = {}
            for w in walkers:
                feet = walker_feet(w, t)
                before, after = walker_feet(w, t - exposure / 2), walker_feet(w, t + exposure / 2)
                for side in ("L", "R"):
                    w["shoes"][side]["object"].matrix_world = feet[side][0]
                    states[w["shoes"][side]["name"]] = {
                        "swing": feet[side][1],
                        "p0": before[side][0] @ Vector((0, 0, 0.04)), "p1": after[side][0] @ Vector((0, 0, 0.04))}
                w["frame_names"] = build_walker_frame(w, feet, t, frame_objects)
            bproc.utility.reset_keyframes()
            bproc.camera.add_camera_pose(cam_mat, frame=0)
            for i, ob in enumerate(o for o in bpy.context.scene.objects if o.type == "MESH"):
                ob.pass_index = i + 1
            data = bproc.renderer.render()
            K = bproc.camera.get_intrinsics_as_K_matrix()
            cam2world = np.array(bproc.camera.get_camera_pose(frame=0))
            inst_map = data["instance_segmaps"][0]
            by_name = {a["name"]: a["idx"] for a in data["instance_attribute_maps"][0]}

            # motion blur from this frame's real motion: the body smears with the walking speed, each
            # shoe along its own projected path during the exposure (a planted shoe hardly moves)
            img = data["colors"][0].astype(np.float32)
            blur = {}
            for w in walkers:
                hip = lambda tt: Vector((*body_center(w, tt), 0.45))  # noqa: E731
                body_px, body_ang = image_motion(K, cam2world, hip(t - exposure / 2), hip(t + exposure / 2))
                ids = [by_name[n] for n in w["frame_names"] if n in by_name]
                img = smear(img, np.isin(inst_map, ids), body_px, body_ang)
                for side in ("L", "R"):
                    name = w["shoes"][side]["name"]
                    st = states[name]
                    px, ang = image_motion(K, cam2world, st["p0"], st["p1"])
                    if name in by_name:
                        img = smear(img, inst_map == by_name[name], px, ang)
                    blur[name] = (px, ang)
            rgb = apply_sequence_effects(img, fx, noise_rng)
            Image.fromarray(rgb).save(sd / "images" / f"{f:06d}.jpg", quality=fx["jpeg_quality"])

            lines, pair_boxes, rows = [], {}, []
            lab = cfg["labels"]
            for sh in shoes:
                idx = by_name.get(sh["name"])
                ys, xs = np.nonzero(inst_map == idx) if idx is not None else (np.array([]), np.array([]))
                in_image, trunc, view, az, dist = v1.shoe_geometry(sh, cam2world, K, width, height, sample)
                px, ang = blur.get(sh["name"], (0, 0.0))
                row = {"frame": f, "track_id": sh["track_id"], "walker": sh["walker"], "side": sh["side"],
                       "visible_px": int(len(xs)), "truncation": round(trunc, 3),
                       "occlusion": round(max(0.0, 1 - len(xs) / in_image), 3) if in_image else 1.0,
                       "view": view, "distance_m": round(dist, 2), "motion_px": px,
                       "swing": states.get(sh["name"], {}).get("swing", False), "labeled": False}
                if len(xs) >= lab["min_visible_px"]:
                    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                    if px > 1:   # as pilot 9: the smear of a moving shoe is part of the shoe
                        ex, ey = int(round(abs(math.cos(ang)) * px / 2)), int(round(abs(math.sin(ang)) * px / 2))
                        x1, x2 = max(0, x1 - ex), min(width, x2 + ex)
                        y1, y2 = max(0, y1 - ey), min(height, y2 + ey)
                    if x2 - x1 >= lab["min_box_px"] and y2 - y1 >= lab["min_box_px"]:
                        lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
                        vis = (1 - row["occlusion"]) * (1 - row["truncation"])   # hidden or outside the image
                        gt.append(f"{f + 1},{sh['track_id']},{x1},{y1},{x2 - x1},{y2 - y1},1,1,{vis:.3f}")
                        row.update({"labeled": True, "box_px": [int(x1), int(y1), int(x2), int(y2)]})
                        if sh["walker"] is not None:
                            b = pair_boxes.setdefault(sh["walker"], [x1, y1, x2, y2])
                            pair_boxes[sh["walker"]] = [min(b[0], x1), min(b[1], y1), max(b[2], x2), max(b[3], y2)]
                rows.append(row)
            pair_lines = []
            for wi, (x1, y1, x2, y2) in sorted(pair_boxes.items()):
                pair_lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                                  f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
                gt_pair.append(f"{f + 1},{wi + 1},{x1},{y1},{x2 - x1},{y2 - y1},1,1,1")
            (sd / "labels" / f"{f:06d}.txt").write_text("".join(x + "\n" for x in lines))
            (sd / "labels_pair" / f"{f:06d}.txt").write_text("".join(x + "\n" for x in pair_lines))
            frame_rows += rows
            clear_objects(frame_objects)

        (sd / "gt" / "gt.txt").write_text("".join(x + "\n" for x in gt))
        (sd / "gt" / "gt_pair.txt").write_text("".join(x + "\n" for x in gt_pair))
        (sd / "meta" / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in frame_rows))
        (sd / "meta" / "sequence.json").write_text(json.dumps(meta, indent=1))
        scene.clear()
        done = s - args.first_seq + 1
        print(f"seq {s}: {len(walkers)} walkers, {n_frames} frames | {done}/{args.num_seqs} "
              f"({(time.time() - t0) / done:.0f} s/seq)", flush=True)


if __name__ == "__main__":
    main()
