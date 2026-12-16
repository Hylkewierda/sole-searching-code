import blenderproc as bproc  # must be the first import

"""Generator v1: pairs of shoes with procedural legs, seen from a low camera.

Per scene: a textured floor, an HDRI (plus optional sun), 0-4 people standing, walking or
lifting a foot, simple distractors, and a few camera poses. Writes per image
  images/<id>.jpg     render after optional blur / noise / JPEG compression
  labels/<id>.txt     YOLO boxes around the visible part of every shoe
  meta/<id>.json      every sampled factor plus per-shoe occlusion, truncation and view,
                      the same attributes the real-data evaluation slices on

Each scene is seeded by (seed, scene index), so any range of scenes can be rendered
separately and gives the same images.

Run with:
    blenderproc run generator/scene_v1.py configs/v1.yaml output/v1 --num-scenes 10 \
        --blender-install-path ./blender
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bpy
import numpy as np
import yaml
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFilter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "generator"))
sys.path.insert(0, str(REPO))
import paths   # DATA_ROOT: assets are read from and renders written to the share, never the local disk
from people_geometry import build_person
from distractor_models import _import_joined, add_asset_distractors, add_occluders, load_distractor_models
from visor import apply_visor, mask_instances, row_share, sample_visor

SHOE_CATEGORY = 1
FLOOR_SIZE_M = 40.0
SKIN_TONES = [(0.96, 0.80, 0.69), (0.89, 0.68, 0.53), (0.78, 0.55, 0.40),
              (0.62, 0.42, 0.29), (0.45, 0.30, 0.21), (0.30, 0.20, 0.14)]


def repo_path(p):
    """Config paths: 'assets/...' lives under DATA_ROOT/assets, everything else (csv lists,
    configs) in the repository."""
    p = Path(p)
    if p.is_absolute():
        return p
    return paths.data_path(p) if p.parts and p.parts[0] == "assets" else REPO / p


def uniform(rng, lo_hi):
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def choose(rng, weights):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


# ------------------------------------------------------------------ materials

def socket(sockets, name, kind):
    return next(s for s in sockets if s.name == name and s.type == kind)


def pbr_material(name, tex_dir, tile_m, tint=None, tint_strength=0.0):
    """Principled material from Poly Haven maps, projected in object space (metres),
    so textures keep their real-world scale on any mesh without UVs."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1 / tile_m,) * 3
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])

    def image(suffix, colorspace):
        path = next(Path(tex_dir).glob(f"*_{suffix}_*.jpg"), None)
        if path is None:
            return None
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(path), check_existing=True)
        node.image.colorspace_settings.name = colorspace
        node.projection = "BOX"
        node.projection_blend = 0.2
        links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node

    diff, rough, nor = image("diff", "sRGB"), image("rough", "Non-Color"), image("nor_gl", "Non-Color")
    if diff is not None:
        color = diff.outputs["Color"]
        if tint is not None and tint_strength > 0:
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = tint_strength
            links.new(color, socket(mix.inputs, "A", "RGBA"))
            socket(mix.inputs, "B", "RGBA").default_value = (*tint, 1.0)
            color = socket(mix.outputs, "Result", "RGBA")
        links.new(color, bsdf.inputs["Base Color"])
    if rough is not None:
        links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    if nor is not None:
        nmap = nodes.new("ShaderNodeNormalMap")
        links.new(nor.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat, mapping


def plain_material(name, color, roughness=0.6):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def random_color(rng):
    h, s, v = rng.random(), rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


# ------------------------------------------------------------------ shoes

def bake_transform(ob):
    ob.data.transform(ob.matrix_world)
    ob.parent = None
    ob.matrix_world = Matrix.Identity(4)


def vertices(ob):
    co = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def canonicalize(ob):
    """Put a shoe mesh in a fixed frame: toe towards +X, sole on z = 0, centred.
    The heel is the end with the highest point (heel counter, boot shaft, high heel)."""
    bake_transform(ob)
    co = vertices(ob)
    ext = co.max(0) - co.min(0)
    if ext[1] > ext[0]:
        ob.data.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
        co = vertices(ob)
    lo, hi = co.min(0), co.max(0)
    ob.data.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
    co = vertices(ob)
    length = co[:, 0].max() - co[:, 0].min()
    front = co[co[:, 0] > 0.25 * length / 2, 2].max()
    back = co[co[:, 0] < -0.25 * length / 2, 2].max()
    if front > back:
        ob.data.transform(Matrix.Rotation(math.pi, 4, "Z"))
    co = vertices(ob)
    ob["dims"] = list(co.max(0) - co.min(0))
    return ob


def mirrored(ob, name):
    new = ob.copy()
    new.data = ob.data.copy()
    new.name = name
    bpy.context.scene.collection.objects.link(new)
    new.data.transform(Matrix.Scale(-1, 4, (0, 1, 0)))
    new.data.flip_normals()
    return new


def keep_one_of_pair(ob):
    """Objaverse files often hold a left+right pair. Rasterize the footprint seen from
    above, find its connected blobs (robust to scans made of loose triangles) and, if there
    are two shoe-sized blobs, keep the vertices of the larger one."""
    co = vertices(ob)
    xy = co[:, :2]
    lo = xy.min(0)
    cell = 0.015 * float((xy.max(0) - lo).max())
    ij = np.floor((xy - lo) / cell).astype(int)
    shape = ij.max(0) + 1
    grid = np.zeros(shape, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid[1:, :] |= grid[:-1, :].copy()      # close one-cell gaps (dilate once)
    grid[:, 1:] |= grid[:, :-1].copy()
    labels = np.zeros(shape, dtype=int)
    n = 0
    for start in zip(*np.nonzero(grid)):
        if labels[start]:
            continue
        n += 1
        stack = [start]
        labels[start] = n
        while stack:
            a, b = stack.pop()
            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (a + da, b + db)
                if 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and grid[q] and not labels[q]:
                    labels[q] = n
                    stack.append(q)
    vlab = labels[ij[:, 0], ij[:, 1]]
    size = {}
    for k in range(1, n + 1):
        pts = xy[vlab == k]
        if len(pts):
            size[k] = float((pts.max(0) - pts.min(0)).max())
    order = sorted(size, key=size.get, reverse=True)
    if len(order) >= 2 and size[order[1]] > 0.6 * size[order[0]]:
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if vlab[v.index] != order[0]], context="VERTS")
        bm.to_mesh(ob.data)
        bm.free()
        return True
    return False


def align_footprint(ob):
    """Rotate about Z so the footprint's principal axis lies along X (Objaverse models
    come at arbitrary yaw); canonicalize() then picks which end is the toe."""
    co = vertices(ob)
    xy = co[:, :2] - co[:, :2].mean(0)
    w, v = np.linalg.eigh(np.cov(xy.T))
    major = v[:, np.argmax(w)]
    ob.data.transform(Matrix.Rotation(-math.atan2(major[1], major[0]), 4, "Z"))
    co = vertices(ob)
    ext = co.max(0) - co.min(0)
    return ext[1] / ext[0]


def split_side_by_side(ob):
    """A footprint about as wide as long is two touching shoes side by side: cut at the
    emptiest strip across the middle of the minor axis and keep the larger half."""
    import bmesh
    y = vertices(ob)[:, 1]
    lo, hi = y.min(), y.max()
    hist, edges = np.histogram(y, bins=40, range=(lo, hi))
    mid = slice(12, 28)                      # only cut in the middle 40%
    k = 12 + int(np.argmin(hist[mid]))
    cut = (edges[k] + edges[k + 1]) / 2
    keep_low = (y < cut).sum() >= (y >= cut).sum()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    drop = [v for v in bm.verts if (v.co.y >= cut) == keep_low]
    bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bm.to_mesh(ob.data)
    bm.free()


def level_and_orient(ob):
    """For Objaverse footwear after canonicalize(): (1) undo a pitch in the file so the
    lowest points at the front and back both touch the floor; (2) choose the toe as the
    wider end of the footprint. The 'highest point is the heel' rule fails for open
    footwear (a slide's band, a clog's open back) but the forefoot is always the wider end."""
    co = vertices(ob)
    L = co[:, 0].max() - co[:, 0].min()
    front, back = co[co[:, 0] > 0.25 * L], co[co[:, 0] < -0.25 * L]
    if len(front) and len(back):
        zf, zb = front[:, 2].min(), back[:, 2].min()
        xf, xb = front[front[:, 2].argmin(), 0], back[back[:, 2].argmin(), 0]
        ob.data.transform(Matrix.Rotation(math.atan2(zf - zb, xf - xb), 4, "Y"))
        co = vertices(ob)
        ob.data.transform(Matrix.Translation((0, 0, -co[:, 2].min())))
    co = vertices(ob)

    def width(sel):
        y = co[sel, 1]
        return y.max() - y.min() if len(y) else 0.0
    if width(co[:, 0] < -0.15 * L) > width(co[:, 0] > 0.15 * L):
        ob.data.transform(Matrix.Rotation(math.pi, 4, "Z"))
    co = vertices(ob)
    ob["dims"] = list(co.max(0) - co.min(0))


def footbed_height(ob):
    """Heights of the surface a bare foot stands on, at the heel and at the ball: low
    quantile of the per-cell top surface (straps and toe posts are the high cells). Two
    values because wedges and heels slope down towards the toe."""
    co = vertices(ob)
    L, W = ob["dims"][0], ob["dims"][1]
    cell = 0.012

    def level(x0, x1):
        sel = co[(np.abs(co[:, 1]) < 0.3 * W) & (co[:, 0] > x0 * L) & (co[:, 0] < x1 * L)]
        if len(sel) == 0:
            return 0.02
        tops = {}
        for k, z in zip(map(tuple, np.floor(sel[:, :2] / cell).astype(int)), sel[:, 2]):
            tops[k] = max(tops.get(k, 0.0), z)
        return float(np.quantile(list(tops.values()), 0.25))
    return level(-0.38, -0.12), level(0.08, 0.32)


def load_shoe_models(shoe_dir, flip_toe=(), types=None, default_length=0.27, exclude=()):
    """Returns {model id: (left template, right template)}; templates are hidden.
    flip_toe: models whose toe direction the heel heuristic gets wrong (checked by eye).
    types: {model id: {"type": ..., "length_m": ...}} from footwear_assets.csv; models not
    listed are closed shoes. Objaverse .glb models have no real scale and are scaled to
    length_m (default_length when empty)."""
    types = types or {}
    models = {}
    for d in sorted(p for p in repo_path(shoe_dir).iterdir() if p.is_dir() and p.name not in exclude):
        obj_file = d / "meshes" / "model.obj"
        gltf = sorted(d.glob("*.gltf"))
        glb = sorted(d.glob("*.glb"))
        if glb:                 # Objaverse: one model, often a pair, arbitrary scale
            ob = _import_joined(glb[0], f"shoe_{d.name}", 80000)
            bake_transform(ob)
            if not ob.data.vertices:
                bpy.data.objects.remove(ob, do_unlink=True)
                continue
            align_footprint(ob)
            if not keep_one_of_pair(ob) and align_footprint(ob) > 0.62:
                split_side_by_side(ob)
            align_footprint(ob)
            left = canonicalize(ob)
            level_and_orient(left)
            if d.name in flip_toe:
                left.data.transform(Matrix.Rotation(math.pi, 4, "Z"))
            length = float(types.get(d.name, {}).get("length_m") or default_length)
            left.data.transform(Matrix.Scale(length / left["dims"][0], 4))
            left["dims"] = [x * length / left["dims"][0] for x in left["dims"]]
            left.name = f"tmpl_{d.name}_L"
            models[d.name] = (left, mirrored(left, f"tmpl_{d.name}_R"))
        elif obj_file.exists():   # Google Scanned Objects: one shoe, texture next to materials/
            ob = bproc.loader.load_obj(str(obj_file), forward_axis="Y", up_axis="Z")[0].blender_obj
            tex = d / "materials" / "textures" / "texture.png"
            for mat in ob.data.materials:
                bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
                img = next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"), None)
                img = img or mat.node_tree.nodes.new("ShaderNodeTexImage")
                img.image = bpy.data.images.load(str(tex), check_existing=True)
                mat.node_tree.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
            left = canonicalize(ob)
            if d.name in flip_toe:
                left.data.transform(Matrix.Rotation(math.pi, 4, "Z"))
            left.name = f"tmpl_{d.name}_L"
            models[d.name] = (left, mirrored(left, f"tmpl_{d.name}_R"))
        elif gltf:              # Poly Haven glTF with separate left/right meshes (rubber_boots)
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(gltf[0]))
            new = {o.name: o for o in set(bpy.data.objects) - before}
            for o in new.values():
                if o.type == "MESH":
                    bake_transform(o)
            meshes = {n: o for n, o in new.items() if o.type == "MESH"}
            for n, o in new.items():
                if o.type != "MESH":
                    bpy.data.objects.remove(o, do_unlink=True)
            groups = {}
            for n, o in meshes.items():   # rubber_boots_l, rubber_boots_dirt_r, ...
                stem, side = n.rsplit("_", 1)
                groups.setdefault(stem, {})[side.lower()] = o
            for stem, sides in groups.items():
                if {"l", "r"} <= set(sides):
                    models[stem] = (canonicalize(sides["l"]), canonicalize(sides["r"]))
                    if stem in flip_toe:
                        for o in models[stem]:
                            o.data.transform(Matrix.Rotation(math.pi, 4, "Z"))
                for o in sides.values():
                    if o not in models.get(stem, ()):
                        bpy.data.objects.remove(o, do_unlink=True)
    for mid, (left, right) in models.items():
        shoe_type = types.get(mid, {}).get("type", "closed")
        fb_heel, fb_ball = footbed_height(left) if shoe_type != "closed" else (0.0, 0.0)
        for o in (left, right):
            o.hide_render = True
            o["category_id"] = 0
            o["shoe_type"] = shoe_type
            o["footbed_m"] = fb_heel
            o["footbed_ball_m"] = fb_ball
    if not models:
        sys.exit(f"no shoe models in {shoe_dir}")
    return models


def foot_matrix(pos, yaw, length, pitch=0.0, pivot="toe", lift=0.0):
    """Toe points along yaw; positive pitch around the toe lifts the heel,
    negative pitch around the heel lifts the toe (heel strike)."""
    px = length / 2 if pivot == "toe" else -length / 2
    tilt = Matrix.Translation((px, 0, 0)) @ Matrix.Rotation(pitch, 4, "Y") @ Matrix.Translation((-px, 0, 0))
    return Matrix.Translation((pos[0], pos[1], lift)) @ Matrix.Rotation(yaw, 4, "Z") @ tilt


# ------------------------------------------------------------------ scene building

class Scene:
    """Objects and materials created for one scene, removed afterwards."""

    def __init__(self):
        self.objects, self.materials = [], []
        self.people_geometry = []
        self.person_objects = {}   # person idx -> stance, object names, centre, swing shoe; for motion blur
        self.movers = {}           # moving distractor name -> centre, speed range; for motion blur
        self.detail_rng = None

    def track(self, ob, mat=None):
        self.objects.append(ob)
        if mat is not None:
            self.materials.append(mat)
            ob.data.materials.clear()
            ob.data.materials.append(mat)
        ob["category_id"] = ob.get("category_id", 0)
        return ob

    def clear(self):
        for ob in self.objects:
            data = ob.data if ob.type == "MESH" and ob.data.users == 1 else None
            bpy.data.objects.remove(ob, do_unlink=True)
            if data is not None and not data.name.startswith("tmpl_"):
                bpy.data.meshes.remove(data)
        for mat in self.materials:
            bpy.data.materials.remove(mat)
        self.objects, self.materials = [], []
        self.people_geometry = []
        self.person_objects = {}
        self.movers = {}


def cone_between(p0, p1, r0, r1, name):
    d = p1 - p0
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=r0, radius2=r1, depth=d.length,
                                    location=(p0 + p1) / 2)
    ob = bpy.context.active_object
    ob.name = name
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
    bpy.ops.object.shade_smooth()
    return ob


def fabric(scene, rng, cfg, fabrics, name):
    tex = fabrics[rng.integers(len(fabrics))]
    mat, _ = pbr_material(name, tex, tile_m=uniform(rng, [0.25, 0.6]), tint=random_color(rng),
                          tint_strength=uniform(rng, cfg["legs"]["tint_strength"]))
    return mat


def add_legs(scene, rng, cfg, fabrics, feet, center, heading, hip_h, idx):
    """feet: list of (matrix, template, side). Builds trousers/skin cones from the ankle
    of each shoe to the hip, plus a box torso so the legs never end in mid-air."""
    style = choose(rng, cfg["legs"]["styles"])
    lateral = Vector((-math.sin(heading), math.cos(heading), 0))
    cloth = fabric(scene, rng, cfg, fabrics, f"trousers_{idx}")
    skin = plain_material(f"skin_{idx}", SKIN_TONES[rng.integers(len(SKIN_TONES))], 0.5)
    scene.materials += [cloth, skin]
    r_wide = uniform(rng, [0.075, 0.10])
    r_slim = uniform(rng, [0.045, 0.06])
    hem_wide = uniform(rng, [0.03, 0.08])
    hem_slim_above = uniform(rng, [-0.01, 0.05])
    # Sample the same legacy choices in both modes. New factors have a separate
    # scene-seeded stream, so the camera/shoes/background/effects stay paired.
    shirt = fabric(scene, rng, cfg, fabrics, f"shirt_{idx}")
    scene.materials.append(shirt)
    if cfg["legs"].get("geometry", "legacy") == "articulated":
        detail = cfg["legs"]["articulated"]
        params = {}
        for name in ("knee_bend_m", "hem_overlap_m", "fold_amplitude_m", "fold_phase_rad", "sock_height_m"):
            factor = detail[name]
            sampled = uniform(scene.detail_rng, factor["range"])
            params[name] = (sampled if factor["randomize"] else factor["fixed"]) if factor["enabled"] else 0.0
        params["rounded_torso"] = detail["rounded_torso"]
        params["upper_body"] = detail["upper_body"]
        # sock_color: fixed linear RGB, or "random" for a colour per person
        sock_color = random_color(scene.detail_rng) if detail["sock_color"] == "random" else detail["sock_color"]
        sock = plain_material(f"socks_{idx}", sock_color, .85)
        scene.materials.append(sock)
        bare = cfg["legs"].get("bare_feet", False)
        info = build_person([(m, t["dims"], side, t.get("shoe_type", "closed") if bare else "closed",
                              (t.get("footbed_m", 0.0), t.get("footbed_ball_m", t.get("footbed_m", 0.0))))
                             for m, t, side in feet],
                            center, heading, hip_h, idx, style, cloth, skin, shirt,
                            sock, scene.track, params)
        scene.people_geometry.append({"person": idx, "hip_height_m": hip_h,
                                      "sock_color": [round(c, 3) for c in sock_color], **info})
        return style
    for mat_w, tmpl, side in feet:
        length, _, height = tmpl["dims"]
        ankle = mat_w @ Vector((-0.2 * length, 0, 0.9 * height))
        hip = Vector((center[0], center[1], 0)) + lateral * (0.09 if side == "L" else -0.09) + Vector((0, 0, hip_h))
        axis = (hip - ankle).normalized()
        if style == "wide_trousers":
            bottom = ankle + axis * ((hem_wide - ankle.z) / axis.z)
            ob = cone_between(bottom, hip, r_wide, r_wide * 1.15, f"leg_{idx}{side}")
            scene.track(ob)
            ob.data.materials.append(cloth)
        elif style == "slim_trousers":
            bottom = ankle + axis * (hem_slim_above / axis.z)
            ob = cone_between(bottom, hip, r_slim, r_slim * 1.5, f"leg_{idx}{side}")
            scene.track(ob)
            ob.data.materials.append(cloth)
        else:  # shorts: bare shin from inside the shoe to above the knee, shorts above
            knee = ankle + axis * 0.5
            shin = cone_between(ankle - axis * 0.03, knee, 0.04, 0.055, f"shin_{idx}{side}")
            scene.track(shin)
            shin.data.materials.append(skin)
            ob = cone_between(knee - axis * 0.05, hip, 0.085, 0.11, f"shorts_{idx}{side}")
            scene.track(ob)
            ob.data.materials.append(cloth)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(center[0], center[1], hip_h + 0.3))
    torso = bpy.context.active_object
    torso.name = f"torso_{idx}"
    torso.scale = (0.22, 0.38, 0.65)
    torso.rotation_euler = (0, 0, heading)
    scene.track(torso)
    torso.data.materials.append(shirt)
    return style


def pick_model(rng, models, model_ids, type_weights=None):
    """Uniform over models, or first a footwear type (weights) and then a model of it.
    Without type_weights the random sequence is the original one."""
    if not type_weights:
        return model_ids[rng.integers(len(model_ids))]
    by_type = {}
    for m in model_ids:
        by_type.setdefault(models[m][0]["shoe_type"], []).append(m)
    weights = {t: w for t, w in type_weights.items() if w > 0 and t in by_type}
    ids = by_type[choose(rng, weights)]
    return ids[rng.integers(len(ids))]


def place_person(rng, cfg, models, model_ids, center, heading, idx, scene, fabrics):
    """Returns shoe records for the two feet of one person."""
    mid = pick_model(rng, models, model_ids, cfg["shoes"].get("type_weights"))
    left_t, right_t = models[mid]
    length = left_t["dims"][0]
    fwd = Vector((math.cos(heading), math.sin(heading), 0))
    lat = Vector((-math.sin(heading), math.cos(heading), 0))
    c = Vector((center[0], center[1], 0))
    stance = choose(rng, cfg["people"]["stances"])
    feet = []
    swing_side = None
    if stance == "standing":
        half = uniform(rng, [0.06, 0.15])
        out = [math.radians(uniform(rng, [0, 20])) for _ in range(2)]
        feet.append((foot_matrix(c + lat * half, heading + out[0], length), left_t, "L", 0.0))
        feet.append((foot_matrix(c - lat * half, heading - out[1], length), right_t, "R", 0.0))
    elif stance == "walking":
        stride = uniform(rng, [0.25, 0.75])
        gap = uniform(rng, [0.04, 0.09])
        front_is_left = rng.random() < 0.5
        heel_strike = rng.random() < 0.5
        fp = math.radians(uniform(rng, [-15, 0])) if heel_strike else 0.0
        bp = math.radians(uniform(rng, [5, 40]))
        sw = cfg["people"].get("swing", {})
        # no extra draw unless the option is on: older configs keep their random stream
        swing = sw.get("probability", 0) > 0 and rng.random() < sw["probability"]
        if swing:
            # mid-swing: the stance foot is flat, the other foot is off the ground near it, toes
            # down after push-off and moving fastest (the foot real cameras smear most)
            fp = 0.0
            bp = math.radians(uniform(rng, sw["pitch_deg"]))
            lift = uniform(rng, sw["height_m"])
            along = uniform(rng, sw["along_stride"]) * stride
        for is_left in (True, False):
            t, side = (left_t, "L") if is_left else (right_t, "R")
            pos = c + lat * (gap if is_left else -gap)
            if is_left == front_is_left:
                m = foot_matrix(pos + fwd * stride / 2, heading, length, fp, "heel")
                feet.append((m, t, side, fp))
            elif swing:
                m = foot_matrix(pos + fwd * along, heading, length, bp, "toe", lift=lift)
                feet.append((m, t, side, bp))
                swing_side = side
            else:
                m = foot_matrix(pos - fwd * stride / 2, heading, length, bp, "toe")
                feet.append((m, t, side, bp))
    else:  # lifted: one foot planted, the other in the air
        lifted_left = rng.random() < 0.5
        for is_left in (True, False):
            t, side = (left_t, "L") if is_left else (right_t, "R")
            pos = c + lat * (0.08 if is_left else -0.08)
            if is_left == lifted_left:
                pitch = math.radians(uniform(rng, [-20, 30]))
                m = foot_matrix(pos + fwd * uniform(rng, [-0.3, 0.3]), heading, length, pitch, "toe",
                                lift=uniform(rng, [0.01, 0.12]))
                feet.append((m, t, side, pitch))
            else:
                feet.append((foot_matrix(pos, heading, length), t, side, 0.0))

    shoes = []
    for k, (m, tmpl, side, pitch) in enumerate(feet):
        inst = tmpl.copy()   # shares mesh and materials with the template
        inst.name = f"shoe_{idx}_{side}"
        bpy.context.scene.collection.objects.link(inst)
        inst.matrix_world = m
        inst.hide_render = False
        inst["category_id"] = SHOE_CATEGORY
        scene.objects.append(inst)
        shoes.append({"name": inst.name, "model": mid, "side": side, "person": idx, "stance": stance,
                      "pitch_deg": round(math.degrees(pitch), 1), "object": inst, "template": tmpl,
                      "type": tmpl.get("shoe_type", "closed"), "worn": True, "swing": side == swing_side})

    style = None
    if cfg["legs"]["enabled"]:
        style = add_legs(scene, rng, cfg, fabrics, [(m, t, s) for m, t, s, _ in feet],
                         center, heading, uniform(rng, [0.8, 0.95]), idx)
    for s in shoes:
        s["legs"] = style
    return shoes


def place_single_shoe(rng, models, model_ids, pos, idx, scene):
    mid = model_ids[rng.integers(len(model_ids))]
    tmpl = models[mid][rng.integers(2)]
    inst = tmpl.copy()
    inst.name = f"shoe_{idx}_S"
    bpy.context.scene.collection.objects.link(inst)
    inst.matrix_world = foot_matrix(pos, uniform(rng, [0, 2 * math.pi]), tmpl["dims"][0])
    inst.hide_render = False
    inst["category_id"] = SHOE_CATEGORY
    scene.objects.append(inst)
    return [{"name": inst.name, "model": mid, "side": "single", "person": idx, "stance": "single",
             "pitch_deg": 0.0, "legs": None, "object": inst, "template": tmpl,
             "type": tmpl.get("shoe_type", "closed"), "worn": False}]


def place_loose_pair(rng, cfg, models, model_ids, pos, idx, scene):
    """A pair nobody is wearing (by a door, at the beach): side by side or kicked apart,
    sometimes one lying on its side. Labeled as shoes like every other shoe."""
    lc = cfg["shoes"]["loose"]
    mid = pick_model(rng, models, model_ids, lc.get("type_weights"))
    heading = uniform(rng, [0, 2 * math.pi])
    lat = Vector((-math.sin(heading), math.cos(heading), 0))
    fwd = Vector((math.cos(heading), math.sin(heading), 0))
    c = Vector((pos[0], pos[1], 0))
    neat = rng.random() < lc.get("neat_probability", 0.6)
    records = []
    for side, tmpl in zip(("L", "R"), models[mid]):
        if neat:
            p_ = c + lat * (uniform(rng, [0.05, 0.09]) * (1 if side == "L" else -1))
            yaw = heading + math.radians(uniform(rng, [-8, 8]))
        else:
            p_ = c + fwd * uniform(rng, [-0.25, 0.25]) + lat * uniform(rng, [-0.3, 0.3])
            yaw = uniform(rng, [0, 2 * math.pi])
        m = foot_matrix(p_, yaw, tmpl["dims"][0])
        if not neat and rng.random() < 0.3:   # flipped onto its side
            w = tmpl["dims"][1]
            m = m @ Matrix.Translation((0, 0, w / 2)) @ Matrix.Rotation(math.pi / 2, 4, "X")
        inst = tmpl.copy()
        inst.name = f"shoe_loose{idx}_{side}"
        bpy.context.scene.collection.objects.link(inst)
        inst.matrix_world = m
        inst.hide_render = False
        inst["category_id"] = SHOE_CATEGORY
        scene.objects.append(inst)
        records.append({"name": inst.name, "model": mid, "side": side, "person": -1 - idx, "stance": "loose",
                        "pitch_deg": 0.0, "legs": None, "object": inst, "template": tmpl,
                        "type": tmpl.get("shoe_type", "closed"), "worn": False})
    return records


def add_distractors(scene, rng, cfg, floors, fabrics, hfov, taken):
    n = int(rng.integers(cfg["distractors"]["count"][0], cfg["distractors"]["count"][1] + 1))
    placed = []
    for i in range(n):
        for _ in range(20):
            d = uniform(rng, cfg["distractors"].get("distance_m", [0.2, 4.0]))
            b = uniform(rng, [-hfov * 0.65, hfov * 0.65])
            pos = (d * math.sin(b), d * math.cos(b))
            if all(math.dist(pos, t) > 0.35 for t in taken):
                break
        size = uniform(rng, cfg["distractors"]["size_m"])
        kind = ["cube", "cylinder", "sphere", "cone"][rng.integers(4)]
        loc = (pos[0], pos[1], size / 2)
        if kind == "cube":
            bpy.ops.mesh.primitive_cube_add(size=size, location=loc)
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(radius=size / 3, depth=size, location=loc)
        elif kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(radius=size / 2, location=loc)
        else:
            bpy.ops.mesh.primitive_cone_add(radius1=size / 3, depth=size, location=loc)
        ob = bpy.context.active_object
        ob.name = f"distractor_{i}"
        ob.rotation_euler[2] = uniform(rng, [0, 2 * math.pi])
        if rng.random() < 0.5:
            pool = floors if rng.random() < 0.5 else fabrics
            mat, _ = pbr_material(f"distractor_{i}", pool[rng.integers(len(pool))], uniform(rng, [0.3, 1.5]))
        else:
            mat = plain_material(f"distractor_{i}", random_color(rng), uniform(rng, [0.2, 0.9]))
        scene.track(ob, mat)
        placed.append({"category": f"primitive_{kind}", "size_m": round(size, 3), "airborne": False,
                       "distance_m": round(math.hypot(*pos), 2)})
    return placed


# ------------------------------------------------------------------ geometry for metadata

def convex_hull(points):
    pts = sorted(set(map(tuple, points)))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = np.array(poly).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def shoe_geometry(shoe, cam2world, K, width, height, sample):
    """Projected silhouette hull of the shoe: truncation by the image border and the
    in-image area (for occlusion), plus the view azimuth (0 = camera sees the toe)."""
    ob = shoe["object"]
    co = sample[shoe["template"].name]
    world = np.array(ob.matrix_world)
    pts = (world @ np.c_[co, np.ones(len(co))].T)
    cam = np.linalg.inv(cam2world) @ pts
    z = -cam[2]
    in_front = z > 1e-3
    u = K[0, 0] * cam[0][in_front] / z[in_front] + K[0, 2]
    v = K[1, 1] * -cam[1][in_front] / z[in_front] + K[1, 2]
    hull = convex_hull(np.round(np.c_[u, v], 1)) if in_front.any() else []
    amodal = polygon_area(hull)
    mask = Image.new("1", (width, height), 0)
    if len(hull) >= 3:
        ImageDraw.Draw(mask).polygon([tuple(p) for p in hull], fill=1)
    in_image = int(np.asarray(mask).sum())
    truncation = 1 - in_image / amodal if amodal > 0 else 1.0
    if not in_front.all():   # part of the shoe is behind the camera plane
        truncation = max(truncation, 0.01)

    center = world[:3, 3]
    to_cam = cam2world[:3, 3] - center
    fwd = world[:3, 0]
    az = math.degrees(math.atan2(fwd[0] * to_cam[1] - fwd[1] * to_cam[0], fwd[0] * to_cam[0] + fwd[1] * to_cam[1]))
    view = "front" if abs(az) < 35 else "back" if abs(az) > 145 else "side"
    dist = float(np.linalg.norm(to_cam[:2]))
    proj = None   # box of the projected silhouette, clipped to the image (the shoe at this frame)
    if len(hull) >= 3:
        hu = np.array(hull)
        proj = [int(max(0, hu[:, 0].min())), int(max(0, hu[:, 1].min())),
                int(min(width, hu[:, 0].max())), int(min(height, hu[:, 1].max()))]
    shoe["_proj_box"] = proj
    return in_image, max(0.0, truncation), view, abs(az), dist


def person_boxes(person_objects, inst_map, by_name, shoe_meta, blurred, width, height, lab):
    """One YOLO box per person (class 0): tight around every visible pixel of that person, so legs,
    trousers, shoes and, when far enough away, torso, arms and head. Same rule as for hand-labeled
    person boxes: visible part only, cut at the image border.

    Motion blur (2D smear modes): the moving body is widened by half its smear length along the blur
    direction, as the shoe boxes are; the shoes themselves use their own (already smeared) shoe boxes.
    Cycles mode: the instance map already holds the rendered smear and is used as is.
    Loose shoes without a person never get a person box. Uses no random draws, so existing configs
    still give the same images and shoe labels.
    Returns the label lines and per-person metadata for meta/<id>.json."""
    shoes_by_name = {e["name"]: e for e in shoe_meta}
    min_px = lab.get("person_min_visible_px", lab["min_visible_px"])
    min_box = lab.get("person_min_box_px", lab["min_box_px"])
    lines, meta = [], []
    for idx, person in person_objects.items():
        body_ids = [by_name[n] for n in person["names"] if n in by_name and n not in person["shoes"]]
        ys, xs = np.nonzero(np.isin(inst_map, body_ids)) if body_ids else (np.array([]), np.array([]))
        boxes, visible = [], int(len(xs))
        b = blurred.get(idx)
        if len(xs):
            x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            if b and b.get("mode") != "cycles" and b.get("px", 0) > 1:
                ang = math.radians(b["angle_deg"])
                ex = int(round(abs(math.cos(ang)) * b["px"] / 2))
                ey = int(round(abs(math.sin(ang)) * b["px"] / 2))
                x1, x2, y1, y2 = max(0, x1 - ex), min(width, x2 + ex), max(0, y1 - ey), min(height, y2 + ey)
            boxes.append((x1, y1, x2, y2))
        for name in person["shoes"]:
            e = shoes_by_name.get(name)
            if e is None:
                continue
            visible += e["visible_px"]
            if e.get("box_px"):
                boxes.append(tuple(e["box_px"]))
            elif e["visible_px"] and name in by_name:   # too small for a shoe label, still part of the person
                sy, sx = np.nonzero(inst_map == by_name[name])
                if len(sx):
                    boxes.append((int(sx.min()), int(sy.min()), int(sx.max()) + 1, int(sy.max()) + 1))
        entry = {"person": idx, "stance": person["stance"], "visible_px": visible, "labeled": False,
                 "blur_px": b.get("px") if b else 0}
        if boxes and visible >= min_px:
            x1, y1 = min(bx[0] for bx in boxes), min(bx[1] for bx in boxes)
            x2, y2 = max(bx[2] for bx in boxes), max(bx[3] for bx in boxes)
            if x2 - x1 >= min_box and y2 - y1 >= min_box:
                lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                             f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
                entry.update({"labeled": True, "box_px": [x1, y1, x2, y2],
                              "truncated": [s for s, hit in (("top", y1 <= 0), ("left", x1 <= 0),
                                                             ("right", x2 >= width), ("bottom", y2 >= height))
                                            if hit]})
        meta.append(entry)
    return lines, meta


def leash_dogs(distractors, person_objects, taken, rng, cfg):
    """Move dog distractors next to a person, as dogs on a leash: with probability cfg['probability']
    a dog is put beside a randomly chosen person at cfg['offset_m'] from that person's centre, to
    the left or right of the walking direction and a little ahead or behind, facing the same way.
    A position closer than cfg['min_gap_m'] to any other person's feet is tried again (up to 20 times);
    without a free spot the dog stays where it was. Only called when the config has `leashed`,
    so other configs keep their random draws."""
    people = list(person_objects.items())
    gap = cfg.get("min_gap_m", 0.25)
    leashed = []   # dogs already put on a leash: two dogs never stand inside each other
    for d in distractors:
        if d.get("category") != "dog" or d.get("name") is None or d.get("airborne"):
            continue
        if rng.random() >= cfg["probability"]:
            continue
        idx, person = people[int(rng.integers(len(people)))]
        cx, cy = person["center"]
        h = person["heading"]
        for _ in range(20):
            side = rng.choice([-1.0, 1.0])
            r = uniform(rng, cfg["offset_m"])
            along = uniform(rng, cfg.get("along_m", [-0.3, 0.5]))
            # heading h: walking direction in the floor plane; left/right is perpendicular to it
            x = cx + along * math.cos(h) - side * r * math.sin(h)
            y = cy + along * math.sin(h) + side * r * math.cos(h)
            if all(math.dist((x, y), t) > gap for t in taken if t != (cx, cy)) and y > 0.3 \
                    and all(math.dist((x, y), q) > rq + d.get("size_m", 0.5) / 2 for q, rq in leashed):
                ob = bpy.data.objects[d["name"]]
                ob.location = (x, y, ob.location[2])
                # long axis along the walking direction; which end is the head is not known per model
                base = 0.0 if ob.dimensions.x >= ob.dimensions.y else math.pi / 2
                ob.rotation_euler = (0, 0, h + base + rng.choice([0.0, math.pi]) + uniform(rng, [-0.3, 0.3]))
                d.update({"position": [x, y], "distance_m": round(math.hypot(x, y), 2), "leashed_to": idx})
                leashed.append(((x, y), d.get("size_m", 0.5) / 2))
                break


def animal_boxes(distractors, inst_map, by_name, moved, width, height, lab, categories=("dog",)):
    """One YOLO box per animal distractor of the given categories (class = index in `categories`),
    tight around its visible pixels and cut at the image border, as for person boxes. A moving
    animal (mover blur) is widened by half its smear length along the blur direction.
    Distractors without a recorded object name (procedural leaves) are skipped. Uses no random
    draws, so existing configs still give the same images, shoe and person labels.
    Returns the label lines and per-animal metadata for meta/<id>.json."""
    min_px = lab.get("animal_min_visible_px", lab["min_visible_px"])
    min_box = lab.get("animal_min_box_px", lab["min_box_px"])
    lines, meta = [], []
    for d in distractors:
        cat, name = d.get("category"), d.get("name")
        if cat not in categories or name is None:
            continue
        idx = by_name.get(name)
        ys, xs = np.nonzero(inst_map == idx) if idx is not None else (np.array([]), np.array([]))
        entry = {"name": name, "category": cat, "id": d.get("id"), "role": d.get("role", "distractor"),
                 "visible_px": int(len(xs)), "labeled": False}
        if len(xs) >= min_px:
            x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            m = moved.get(name)
            if m and m.get("px", 0) > 1:
                ang = math.radians(m.get("angle_deg", 0.0))
                ex = int(round(abs(math.cos(ang)) * m["px"] / 2))
                ey = int(round(abs(math.sin(ang)) * m["px"] / 2))
                x1, x2, y1, y2 = max(0, x1 - ex), min(width, x2 + ex), max(0, y1 - ey), min(height, y2 + ey)
            if x2 - x1 >= min_box and y2 - y1 >= min_box:
                lines.append(f"{categories.index(cat)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                             f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
                entry.update({"labeled": True, "box_px": [x1, y1, x2, y2],
                              "truncated": [s for s, hit in (("top", y1 <= 0), ("left", x1 <= 0),
                                                             ("right", x2 >= width), ("bottom", y2 >= height))
                                            if hit]})
        meta.append(entry)
    return lines, meta


# ------------------------------------------------------------------ effects

def directional_blur(img, length, angle):
    pad = length
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    acc = np.zeros_like(img)
    h, w = img.shape[:2]
    steps = np.linspace(-length / 2, length / 2, length)
    for t in steps:
        dx, dy = int(round(t * math.cos(angle))), int(round(t * math.sin(angle)))
        acc += padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
    return acc / len(steps)


def keyframe_person_motion(person_objects, shoes, pm, rng, poses):
    """mode "cycles" (pilot 11): real motion blur rendered by Cycles instead of a 2D smear afterwards.

    Every walking person (with probability pm["probability"]) moves during the exposure: the body
    and both legs translate along the walking direction by speed x exposure; each foot with its
    own lower leg moves foot_speed_factor times as far (the swing foot fastest, the planted foot
    rolling off its heel a little), and the swing foot also rotates around its toe. The objects get
    keyframes at frame k -/+ 0.25 around every camera frame k and the renderer integrates over a
    shutter of 0.5 frame, so the smear of trouser leg and shoe, half-transparent over the
    background, comes from the rendering itself. At the frame itself the objects are where they
    were placed, so the segmentation (and the label box) is the shoe at mid-exposure.
    Draws only from `rng`, a stream of its own, so the scene layout stays the same as without blur.
    Returns {person idx: info} for the meta file."""
    by_shoe = {s["name"]: s for s in shoes}
    info = {}
    prob = pm["probability"]
    if isinstance(prob, (list, tuple)):
        # pilot 12: blur strength randomised per scene (share of blurred walkers), so that the
        # renders cover sharp and smeared cameras instead of one camera's statistics
        prob = uniform(rng, prob)
    for idx, person in person_objects.items():
        if person["stance"] not in pm.get("stances", ["walking"]) or rng.random() >= prob:
            continue
        speed = uniform(rng, pm["speed_mps"])
        lo, hi = pm["exposure_s"]
        exposure = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        h = person.get("heading", 0.0)
        fwd = Vector((math.cos(h), math.sin(h), 0))
        body = speed * exposure
        swing = person.get("swing_shoe")
        feet = {}
        for name in person["shoes"]:
            side = name.rsplit("_", 1)[-1]
            key = "swing_speed_factor" if name == swing else "foot_speed_factor"
            factor = uniform(rng, pm[key])
            rot = math.radians(uniform(rng, pm.get("swing_rotation_deg", [0, 0]))) if name == swing else 0.0
            feet[side] = {"shoe": name, "factor": factor, "rot": rot}
        moved = {}
        for name in person["names"]:
            ob = bpy.data.objects.get(name)
            if ob is None:
                continue
            # leg parts carry "<idx><side>" (shin_0L, trousers_0L, sock_0L, foot_0L, toe_0L1, leg_0L),
            # shoes "shoe_<idx>_<side>"; the rest (torso, pelvis, head, arms) moves with the body
            side = next((sd for sd in feet if f"_{idx}{sd}" in name or name == feet[sd]["shoe"]), None)
            f = feet[side]["factor"] if side else 1.0
            rot = feet[side]["rot"] if side and name == feet[side]["shoe"] else 0.0
            mid = ob.matrix_world.copy()
            half = fwd * (body * f / 2)
            length = by_shoe[name]["template"]["dims"][0] if name in by_shoe else 0.0
            for k in range(poses):
                for sign, frame in ((-1, k - 0.25), (1, k + 0.25)):
                    m = Matrix.Translation(half * sign) @ mid
                    if rot:
                        # rotate around the toe (local +x end of the shoe): toe-off -> swing
                        toe = mid @ Vector((length / 2, 0, 0))
                        axis = (mid.to_3x3() @ Vector((0, 1, 0))).normalized()
                        m = (Matrix.Translation(half * sign) @ Matrix.Translation(toe)
                             @ Matrix.Rotation(rot / 2 * sign, 4, axis) @ Matrix.Translation(-toe) @ mid)
                    ob.matrix_world = m
                    ob.keyframe_insert("location", frame=frame)
                    ob.keyframe_insert("rotation_quaternion" if ob.rotation_mode == "QUATERNION"
                                       else "rotation_euler", frame=frame)
            ob.matrix_world = mid
            if ob.animation_data and ob.animation_data.action:
                for fc in ob.animation_data.action.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"
            moved[name] = round(body * f, 4)
        info[idx] = {"mode": "cycles", "speed_mps": round(speed, 2), "exposure_s": round(exposure, 4),
                     "body_shift_m": round(body, 4), "swing_shoe": swing,
                     "shoe_shift_m": {feet[sd]["shoe"]: round(body * feet[sd]["factor"], 4) for sd in feet},
                     "swing_rotation_deg": round(math.degrees(feet[swing.rsplit("_", 1)[-1]]["rot"]), 1)
                     if swing else 0.0}
    return info


def hold_camera_over_shutter(poses):
    """The camera poses are keyframes at frames 0..poses-1; with motion blur on, the renderer would
    blend neighbouring poses over the shutter. Repeat every pose at k -/+ 0.25 so it stands still."""
    cam = bpy.context.scene.camera
    for k in range(poses):
        bpy.context.scene.frame_set(k)
        m = cam.matrix_world.copy()
        for frame in (k - 0.25, k + 0.25):
            cam.matrix_world = m
            cam.keyframe_insert("location", frame=frame)
            cam.keyframe_insert("rotation_euler", frame=frame)
    bpy.context.scene.frame_set(0)


def person_motion_blur(rgb, inst_map, by_name, person_objects, rng, cfg, cam_pos=None, fx=None):
    """Blur only walking people (legs and shoes) along a mostly horizontal direction, as a
    slow shutter does with people passing a static camera; the background stays sharp.

    mode "fixed" (pilot 6): one random length per person. mode "physical" (pilot 7): length =
    speed x exposure x focal length / distance, so near people smear more; with a swing foot
    the stance shoe stays sharp and the swing shoe moves swing_speed_factor times faster.
    Returns the image and {person idx: {"px", "angle_deg", ...}} for the people that were blurred."""
    pm = cfg.get("person_motion_blur")
    img = rgb.astype(np.float32)
    if not cfg["enabled"] or not pm or pm.get("mode") == "cycles":   # cycles: blur is in the rendering
        return img, {}
    physical = pm.get("mode", "fixed") == "physical"
    blurred = {}
    for idx, person in person_objects.items():
        if person["stance"] != "walking" or rng.random() >= pm["probability"]:
            continue
        swing = person.get("swing_shoe")
        # the planted foot does not move during the swing of the other one
        stance_shoes = [n for n in person["shoes"] if n != swing] if physical and swing else []
        ids = [by_name[n] for n in person["names"] if n in by_name and n not in stance_shoes]
        mask = np.isin(inst_map, ids)
        if not mask.any():
            continue
        # draw order kept as in pilot 6 (length, then angle) so its renders stay reproducible
        if physical:
            speed = uniform(rng, pm["speed_mps"])
            lo, hi = pm["exposure_s"]
            exposure = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            dist = max(0.15, math.dist(cam_pos[:2], person["center"]))
            length = int(min(pm["max_px"], max(1, round(speed * exposure * fx / dist))))
        else:
            length = int(rng.integers(pm["px"][0], pm["px"][1] + 1))
        angle = math.radians(rng.normal(0, pm.get("angle_jitter_deg", 10)))
        info = {"px": length, "angle_deg": round(math.degrees(angle), 1)}
        if length > 1:
            # blur the person and its mask together, then blend: the smear also covers background pixels
            soft = directional_blur(mask[..., None].astype(np.float32), length, angle)[..., 0]
            moving = directional_blur(img * mask[..., None], length, angle)
            img = moving + img * (1 - soft[..., None])   # premultiplied "over" composite
        if physical:
            info.update({"speed_mps": round(speed, 2), "exposure_s": round(exposure, 4),
                         "distance_m": round(dist, 2), "stance_shoes": stance_shoes})
            if swing and swing in by_name:
                factor = uniform(rng, pm["swing_speed_factor"])
                swing_px = int(min(pm["max_px"], round(length * factor)))
                extra = int(round(math.sqrt(max(0, swing_px ** 2 - length ** 2))))
                smask = (inst_map == by_name[swing])
                if extra > 1 and smask.any():
                    soft = np.clip(directional_blur(smask[..., None].astype(np.float32), swing_px, angle)[..., 0]
                                   * 1.5, 0, 1)
                    img = directional_blur(img, extra, angle) * soft[..., None] + img * (1 - soft[..., None])
                info.update({"swing_shoe": swing, "swing_px": swing_px})
        blurred[idx] = info
    return img, blurred


def mover_motion_blur(img, inst_map, by_name, movers, rng, cfg, cam_pos, fx):
    """Physical motion blur for moving distractors (bicycles riding past): same model as for
    people, length = speed x exposure x focal px / distance, along the image horizontal."""
    pm = cfg.get("person_motion_blur")
    if not cfg["enabled"] or not pm or pm.get("mode") != "physical" or not movers:
        return img, {}
    moved = {}
    for name, m in movers.items():
        if name not in by_name:
            continue
        mask = inst_map == by_name[name]
        if not mask.any():
            continue
        speed = uniform(rng, m["speed_mps"])
        lo, hi = pm["exposure_s"]
        exposure = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        dist = max(0.15, math.dist(cam_pos[:2], m["center"]))
        length = int(min(pm["max_px"], max(1, round(speed * exposure * fx / dist))))
        angle = math.radians(rng.normal(0, pm.get("angle_jitter_deg", 10)))
        if length > 1:
            soft = directional_blur(mask[..., None].astype(np.float32), length, angle)[..., 0]
            moving = directional_blur(img * mask[..., None], length, angle)
            img = moving + img * (1 - soft[..., None])
        moved[name] = {"px": length, "angle_deg": round(math.degrees(angle), 1), "speed_mps": round(speed, 2),
                       "distance_m": round(dist, 2)}
    return img, moved


def apply_effects(rgb, rng, cfg):
    img = rgb.astype(np.float32)
    info = {"motion_blur_px": 0, "noise_sigma": 0.0, "jpeg_quality": 95}
    if not cfg["enabled"]:
        return img.clip(0, 255).astype(np.uint8), info
    if rng.random() < cfg["motion_blur_probability"]:
        length = int(rng.integers(cfg["motion_blur_px"][0], cfg["motion_blur_px"][1] + 1))
        angle = uniform(rng, [0, math.pi])
        pad = length
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        acc = np.zeros_like(img)
        h, w = img.shape[:2]
        steps = np.linspace(-length / 2, length / 2, length)
        for t in steps:
            dx, dy = int(round(t * math.cos(angle))), int(round(t * math.sin(angle)))
            acc += padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
        img = acc / len(steps)
        info["motion_blur_px"] = length
    if cfg.get("defocus_sigma"):
        # soft, low-resolution cameras: whole-frame Gaussian blur
        ds = uniform(rng, cfg["defocus_sigma"])
        img = np.asarray(Image.fromarray(img.clip(0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(ds)), dtype=np.float32)
        info["defocus_sigma"] = round(ds, 2)
    if cfg.get("desaturate"):
        a = uniform(rng, cfg["desaturate"])
        gray = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        img = img * (1 - a) + gray[..., None] * a
        info["desaturate"] = round(a, 2)
    sigma = uniform(rng, cfg["noise_sigma"])
    img = img + rng.normal(0, sigma, img.shape)
    info["noise_sigma"] = round(sigma, 2)
    info["jpeg_quality"] = int(rng.integers(cfg["jpeg_quality"][0], cfg["jpeg_quality"][1] + 1))
    return img.clip(0, 255).astype(np.uint8), info


# ------------------------------------------------------------------ main

def git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("output_dir")
    ap.add_argument("--first-scene", type=int, default=0)
    ap.add_argument("--num-scenes", type=int, default=10)
    ap.add_argument("--save-blend", action="store_true",
                    help="also save every scene as blend/<scene>.blend (camera poses as keyframes) for inspection")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if cfg["legs"].get("geometry", "legacy") not in ("legacy", "articulated"):
        raise ValueError("legs.geometry must be legacy or articulated")
    paths.require_data_root()
    out = paths.data_path(args.output_dir, paths.RENDERS)
    for sub in ("images", "labels", "labels_person", "labels_dog", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    bproc.init()
    bproc.renderer.set_max_amount_of_samples(cfg["render"]["samples"])
    bproc.renderer.set_noise_threshold(cfg["render"]["noise_threshold"])
    bproc.renderer.enable_segmentation_output(map_by=["instance", "category_id", "name"],
                                              default_values={"category_id": 0})
    width, height = cfg["resolution"]
    pm_cfg = cfg["effects"].get("person_motion_blur") or {}
    cycles_blur = cfg["effects"]["enabled"] and pm_cfg.get("mode") == "cycles"
    if cycles_blur:
        bpy.context.scene.render.use_motion_blur = True
        bpy.context.scene.render.motion_blur_shutter = 0.5    # keyframes at k -/+ 0.25 span the exposure
        bpy.context.scene.render.motion_blur_position = "CENTER"

    types = {}
    if cfg["shoes"].get("types"):
        with open(repo_path(cfg["shoes"]["types"])) as f:
            types = {r["id"]: r for r in csv.DictReader(f)}
    exclude_shoes = set(cfg["shoes"].get("exclude", []))
    models = load_shoe_models(cfg["shoes"]["dirs"], set(cfg["shoes"].get("flip_toe", [])), types,
                              cfg["shoes"].get("objaverse_length_m", 0.27), exclude_shoes)
    if not cfg["shoes"].get("types"):
        # configs from before the footwear types: only the original GSO / Poly Haven shoes
        exclude_shoes |= {m for m in models if any((repo_path(cfg["shoes"]["dirs"]) / m).glob("*.glb"))}
    for m in exclude_shoes & set(models):
        for t in models.pop(m):
            bpy.data.objects.remove(t, do_unlink=True)
    model_ids = sorted(models)
    if not cfg["shoes"]["randomize"]:
        model_ids = [cfg["shoes"]["fixed"]["model"]]
    # vertex samples per template for projecting silhouettes
    sample = {}
    for left, right in models.values():
        for t in (left, right):
            co = vertices(t)
            sample[t.name] = co[np.random.default_rng(0).choice(len(co), min(800, len(co)), replace=False)]

    floors = sorted(p for p in repo_path(cfg["floor"]["dir"]).iterdir() if p.is_dir())
    fabrics = sorted(p for p in repo_path("assets/fabrics").iterdir() if p.is_dir())
    hdris = sorted(repo_path(cfg["lighting"]["dir"]).glob("*.hdr"))
    # distractors.mode: primitives (original shapes; configs without `mode`) or assets
    # (downloaded animal/litter/street models plus procedural leaves)
    dmode = cfg["distractors"].get("mode", "primitives")
    if dmode not in ("primitives", "assets"):
        raise ValueError("distractors.mode must be primitives or assets")
    distractor_models = {}
    if cfg["distractors"]["enabled"] and dmode == "assets":
        distractor_models = load_distractor_models(repo_path(cfg["distractors"]["dir"]),
                                                   [c for c in cfg["distractors"]["category_weights"] if c != "leaf"],
                                                   cfg["distractors"].get("max_faces", 80000),
                                                   set(cfg["distractors"].get("exclude", [])))
        print("distractor models:", {c: len(v) for c, v in distractor_models.items()}, flush=True)

    bpy.ops.mesh.primitive_plane_add(size=FLOOR_SIZE_M, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "floor"
    floor["category_id"] = 0
    floor_mats = {}

    sun = bproc.types.Light()
    sun.set_type("SUN")

    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "dataset.yaml").write_text(f"path: {out.resolve()}\ntrain: images\nval: images\nnames:\n  0: shoe\n")
    run_info = {"generator": "scene_v1", "git_commit": git_commit(), "blender": bpy.app.version_string,
                "seed": cfg["seed"], "first_scene": args.first_scene, "num_scenes": args.num_scenes,
                "shoe_models": model_ids, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"run_{args.first_scene:06d}.json").write_text(json.dumps(run_info, indent=1))

    poses = cfg["poses_per_scene"]
    scene = Scene()
    t0 = time.time()
    for s in range(args.first_scene, args.first_scene + args.num_scenes):
        ids = [f"{s * poses + k:06d}" for k in range(poses)]
        if all((out / "images" / f"{i}.jpg").exists() for i in ids):
            continue
        rng = np.random.default_rng([cfg["seed"], s])
        scene.detail_rng = np.random.default_rng([cfg["seed"], s, 1701])
        bproc.utility.reset_keyframes()
        meta = {"scene": s}

        # floor
        fc = cfg["floor"]
        if fc["randomize"]:
            tex, tile = floors[rng.integers(len(floors))], uniform(rng, fc["tile_m"])
        else:
            name = fc["fixed"]["texture"]
            tex = next(p for p in floors if p.name == name) if name else floors[0]
            tile = fc["fixed"]["tile_m"]
        if tex.name not in floor_mats:
            floor_mats[tex.name] = pbr_material(f"floor_{tex.name}", tex, 1.0)
        mat, mapping = floor_mats[tex.name]
        mapping.inputs["Scale"].default_value = (1 / tile,) * 3
        mapping.inputs["Rotation"].default_value = (0, 0, uniform(rng, [0, math.pi]) if fc["randomize"] else 0)
        floor.data.materials.clear()
        floor.data.materials.append(mat)
        meta["floor"] = {"texture": tex.name, "tile_m": round(tile, 2)}

        # lighting
        lc = cfg["lighting"]
        if lc["randomize"]:
            hdri, strength = hdris[rng.integers(len(hdris))], uniform(rng, lc["strength"])
            rot = uniform(rng, [0, 2 * math.pi])
            use_sun = rng.random() < lc["sun_probability"]
        else:
            name = lc["fixed"]["hdri"]
            hdri = next(p for p in hdris if p.stem.startswith(name)) if name else hdris[0]
            strength, rot, use_sun = lc["fixed"]["strength"], 0.0, False
        bproc.world.set_world_background_hdr_img(str(hdri), strength=strength, rotation_euler=[0, 0, rot])
        sun_info = None
        if use_sun:
            elev = math.radians(uniform(rng, lc["sun_elevation_deg"]))
            azim = uniform(rng, [0, 2 * math.pi])
            energy = uniform(rng, lc["sun_energy"])
            sun.set_energy(energy)
            sun.set_rotation_euler([math.pi / 2 - elev, 0, azim])
            sun_info = {"elevation_deg": round(math.degrees(elev), 1), "energy": round(energy, 2)}
        else:
            sun.set_energy(0)
        meta["lighting"] = {"hdri": hdri.stem, "strength": round(strength, 2), "sun": sun_info}

        # camera intrinsics (shared by the poses of this scene)
        cc = cfg["camera"]
        hfov = math.radians(uniform(rng, cc["hfov_deg"]) if cc["randomize"] else cc["fixed"]["hfov_deg"])
        bproc.camera.set_intrinsics_from_blender_params(lens=hfov, image_width=width, image_height=height,
                                                        clip_start=0.005, lens_unit="FOV")

        # people and shoes, placed in front of the base camera (origin, looking along +Y)
        pc = cfg["people"]
        n_people = int(rng.choice(len(pc["count_weights"]), p=np.array(pc["count_weights"]) / sum(pc["count_weights"])))
        shoes, centers = [], []
        for idx in range(n_people):
            for _ in range(30):
                if pc.get("distance_sampling", "uniform") == "log_uniform":
                    # equal probability per doubling of distance: near people are as common
                    # between 0.25-0.5 m as between 1.5-3 m
                    lo, hi = pc["distance_m"]
                    d = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
                else:
                    d = uniform(rng, pc["distance_m"])
                b = uniform(rng, [-hfov / 2 * pc["bearing_margin"], hfov / 2 * pc["bearing_margin"]])
                center = (d * math.sin(b), d * math.cos(b))
                if all(math.dist(center, c) > 0.5 for c in centers):
                    break
            centers.append(center)
            if pc["pairs"]:
                # no extra draw unless the option is on: older configs keep their random stream
                if pc.get("crossing_probability", 0.0) > 0 and rng.random() < pc["crossing_probability"]:
                    # walking across the view (as past a camera next to a pavement): heading along +-X
                    heading = rng.choice([0.0, math.pi]) + math.radians(rng.normal(0, pc.get("crossing_jitter_deg", 20)))
                elif pc.get("toward_probability", 0.0) > 0 and rng.random() < pc["toward_probability"]:
                    # walking straight toward or away from the camera (front and back views of the legs):
                    # heading along the line from the person to the camera, either way
                    heading = (math.atan2(-center[1], -center[0]) + rng.choice([0.0, math.pi])
                               + math.radians(rng.normal(0, pc.get("toward_jitter_deg", 20))))
                else:
                    heading = uniform(rng, [0, 2 * math.pi])
                first = len(scene.objects)
                new_shoes = place_person(rng, cfg, models, model_ids, center, heading, idx, scene, fabrics)
                scene.person_objects[idx] = {
                    "stance": new_shoes[0]["stance"] if new_shoes else None,
                    "names": [o.name for o in scene.objects[first:]], "center": center, "heading": float(heading),
                    "swing_shoe": next((sh["name"] for sh in new_shoes if sh.get("swing")), None),
                    "shoes": [sh["name"] for sh in new_shoes]}
                shoes += new_shoes
            else:
                shoes += place_single_shoe(rng, models, model_ids, center, idx, scene)
        meta["distractors"] = []
        lc = cfg["shoes"].get("loose", {})
        if lc.get("probability", 0) > 0 and rng.random() < lc["probability"]:
            for k in range(int(rng.integers(lc["count"][0], lc["count"][1] + 1))):
                for _ in range(30):
                    d = float(math.exp(rng.uniform(math.log(lc["distance_m"][0]), math.log(lc["distance_m"][1]))))
                    b = uniform(rng, [-hfov / 2, hfov / 2])
                    pos = (d * math.sin(b), d * math.cos(b))
                    if all(math.dist(pos, c) > 0.5 for c in centers):
                        break
                centers.append(pos)
                shoes += place_loose_pair(rng, cfg, models, model_ids, pos, k, scene)
        if cfg["distractors"]["enabled"]:
            if dmode == "assets":
                meta["distractors"] = add_asset_distractors(scene, rng, cfg, distractor_models, hfov, centers,
                                                            plain_material)
            else:
                meta["distractors"] = add_distractors(scene, rng, cfg, floors, fabrics, hfov, centers)
            leash = cfg["distractors"].get("leashed", {})
            if leash.get("probability", 0) > 0 and scene.person_objects:
                leash_dogs(meta["distractors"], scene.person_objects, centers, rng, leash)
            mv = cfg["distractors"].get("moving", {})
            for d in meta["distractors"]:
                if d["category"] not in mv.get("categories", []) or rng.random() >= mv["probability"]:
                    continue
                # riding across the view: turn the model's long axis along +-X, record it for the blur
                ob = bpy.data.objects[d["name"]]
                if "leashed_to" in d:   # walks with its person: keep the leash orientation
                    d["moving"] = True
                    spd = mv["speed_mps"][d["category"]] if isinstance(mv["speed_mps"], dict) else mv["speed_mps"]
                    scene.movers[d["name"]] = {"center": tuple(d["position"]), "speed_mps": spd}
                    continue
                along_x = ob.dimensions.x >= ob.dimensions.y
                yaw = (0.0 if along_x else math.pi / 2) + rng.choice([0.0, math.pi]) \
                    + math.radians(rng.normal(0, mv.get("heading_jitter_deg", 10)))
                ob.rotation_euler = (0, 0, yaw)
                d["moving"] = True
                spd = mv["speed_mps"]
                if isinstance(spd, dict):   # per category, e.g. {bicycle: [2.5, 7.0], dog: [0.8, 2.2]}
                    spd = spd[d["category"]]
                scene.movers[d["name"]] = {"center": tuple(d["position"]), "speed_mps": spd}
            oc = cfg["distractors"].get("occluders", {})
            if dmode == "assets" and oc.get("probability", 0) > 0 and rng.random() < oc["probability"]:
                meta["distractors"] += add_occluders(scene, rng, cfg, distractor_models, shoes, plain_material)

        # camera poses
        cams = []
        for k in range(poses):
            if cc["randomize"]:
                h, pitch, roll = uniform(rng, cc["height_m"]), uniform(rng, cc["pitch_deg"]), uniform(rng, cc["roll_deg"])
                yaw = uniform(rng, [-0.3 * hfov, 0.3 * hfov])
                xy = (uniform(rng, [-0.2, 0.2]), uniform(rng, [-0.3, 0.3]))
            else:
                h, pitch, roll = cc["fixed"]["height_m"], cc["fixed"]["pitch_deg"], cc["fixed"]["roll_deg"]
                yaw, xy = 0.0, (0.0, 0.0)
            rot = [math.pi / 2 - math.radians(pitch), math.radians(roll), yaw]
            bproc.camera.add_camera_pose(bproc.math.build_transformation_mat([xy[0], xy[1], h], rot), frame=k)
            cams.append({"height_m": round(h, 3), "pitch_deg": round(pitch, 1), "roll_deg": round(roll, 1),
                         "yaw_deg": round(math.degrees(yaw), 1), "hfov_deg": round(math.degrees(hfov), 1)})

        # BlenderProc assigns segmentation ids only when segmentation is enabled; objects made
        # per scene need fresh ids (the id -> object lookup after rendering uses pass_index).
        for i, ob in enumerate(o for o in bpy.context.scene.objects if o.type == "MESH"):
            ob.pass_index = i + 1
        if args.save_blend:
            # write only this scene's visible objects: hidden shoe/distractor templates are
            # unlinked for the write (otherwise every file holds the whole asset library)
            (out / "blend").mkdir(exist_ok=True)
            bl_scene = bpy.context.scene
            hidden = [(c, o) for c in [bl_scene.collection, *bl_scene.collection.children_recursive]
                      for o in c.objects if o.hide_render]
            for c, o in hidden:
                c.objects.unlink(o)
            bpy.data.libraries.write(str((out / "blend" / f"scene_{s:06d}.blend").resolve()), {bl_scene},
                                     path_remap="ABSOLUTE", compress=True)
            for c, o in hidden:
                c.objects.link(o)
        cycles_info = {}
        if cycles_blur:
            cycles_info = keyframe_person_motion(scene.person_objects, shoes, pm_cfg,
                                                 np.random.default_rng([cfg["seed"], s, 2011]), poses)
            hold_camera_over_shutter(poses)
        data = bproc.renderer.render()
        K = bproc.camera.get_intrinsics_as_K_matrix()
        lab = cfg["labels"]
        for k, img_id in enumerate(ids):
            cam2world = bproc.camera.get_camera_pose(frame=k)
            inst_map = data["instance_segmaps"][k]
            by_name = {a["name"]: a["idx"] for a in data["instance_attribute_maps"][k]}
            colors, blurred = person_motion_blur(data["colors"][k], inst_map, by_name, scene.person_objects,
                                                 rng, cfg["effects"], np.array(cam2world)[:3, 3], K[0, 0])
            colors, moved = mover_motion_blur(colors, inst_map, by_name, scene.movers, rng, cfg["effects"],
                                              np.array(cam2world)[:3, 3], K[0, 0])
            # privacy visor over the lens (effects.visor): own random stream, so scenes and all other effects
            # stay identical to the same config without a visor
            visor_p = sample_visor(np.random.default_rng([cfg["seed"], s, k, 3001]), cfg["effects"].get("visor"))
            if visor_p:
                share = row_share(height, K[1, 1], K[1, 2], visor_p)
                colors, visor_info = apply_visor(colors, share, visor_p)
            rgb, fx = apply_effects(colors, rng, cfg["effects"])
            if visor_p:
                fx["visor"] = visor_info
                inst_map = mask_instances(inst_map, share, visor_p["min_share"])   # labels: visible part only
            if cycles_blur:
                blurred = cycles_info
            fx["person_motion_blur"] = {str(i): b for i, b in blurred.items()}
            if moved:
                fx["mover_motion_blur"] = moved
            Image.fromarray(rgb).save(out / "images" / f"{img_id}.jpg", quality=fx["jpeg_quality"])

            lines, shoe_meta = [], []
            for sh in shoes:
                idx = by_name.get(sh["name"])
                ys, xs = np.nonzero(inst_map == idx) if idx is not None else (np.array([]), np.array([]))
                in_image, trunc, view, az, dist = shoe_geometry(sh, cam2world, K, width, height, sample)
                entry = {key: sh[key] for key in ("name", "model", "side", "person", "stance", "pitch_deg", "legs")}
                entry.update({"type": sh.get("type", "closed"), "worn": sh.get("worn", True)})
                entry.update({"visible_px": int(len(xs)), "truncation": round(trunc, 3),
                              "occlusion": round(max(0.0, 1 - len(xs) / in_image), 3) if in_image else 1.0,
                              "view": view, "azimuth_deg": round(az, 1), "distance_m": round(dist, 2),
                              "proj_box_px": sh.get("_proj_box"),
                              "labeled": False})
                proj = sh.get("_proj_box")
                if cycles_blur and pm_cfg.get("labels_without_blur", False) and proj is not None and len(xs):
                    # pilot 11b: Cycles also smears the instance segmentation, so a moving shoe's mask
                    # contains its ghost. Keep only mask pixels inside the projected silhouette box of
                    # the shoe at the frame itself (mid-exposure); occlusion still comes from the mask.
                    keep = (xs >= proj[0]) & (xs < proj[2]) & (ys >= proj[1]) & (ys < proj[3])
                    xs, ys = xs[keep], ys[keep]
                    entry["visible_px"] = int(len(xs))
                if len(xs) >= lab["min_visible_px"]:
                    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                    b = blurred.get(sh["person"])
                    if b and b.get("mode") != "cycles" and sh["name"] not in b.get("stance_shoes", []):
                        # 2D smear (pilots 6-10): the smear of a moving shoe is part of the shoe.
                        # cycles mode: the box is the shoe at mid-exposure, as the hand labels are
                        length = b["swing_px"] if b.get("swing_shoe") == sh["name"] else b["px"]
                        ang = math.radians(b["angle_deg"])
                        ex, ey = int(round(abs(math.cos(ang)) * length / 2)), int(round(abs(math.sin(ang)) * length / 2))
                        x1, x2 = max(0, x1 - ex), min(width, x2 + ex)
                        y1, y2 = max(0, y1 - ey), min(height, y2 + ey)
                    if x2 - x1 >= lab["min_box_px"] and y2 - y1 >= lab["min_box_px"]:
                        lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
                        entry.update({"labeled": True, "box_px": [int(x1), int(y1), int(x2), int(y2)]})
                shoe_meta.append(entry)
            person_lines, person_meta = person_boxes(scene.person_objects, inst_map, by_name, shoe_meta, blurred,
                                                     width, height, lab)
            (out / "labels" / f"{img_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            (out / "labels_person" / f"{img_id}.txt").write_text(
                "\n".join(person_lines) + ("\n" if person_lines else ""))
            dog_lines, dog_meta = animal_boxes(meta["distractors"], inst_map, by_name, moved, width, height, lab)
            (out / "labels_dog" / f"{img_id}.txt").write_text("\n".join(dog_lines) + ("\n" if dog_lines else ""))
            (out / "meta" / f"{img_id}.json").write_text(json.dumps(
                {**meta, "image": img_id, "camera": cams[k], "effects": fx, "people": n_people,
                 "people_geometry": scene.people_geometry,
                 "shoes": shoe_meta, "persons": person_meta, "dogs": dog_meta}, indent=1))
        scene.clear()
        done = s - args.first_scene + 1
        print(f"scene {s}: {n_people} people, {len(shoes)} shoes | {done}/{args.num_scenes} "
              f"({(time.time() - t0) / done:.1f} s/scene)", flush=True)


if __name__ == "__main__":
    main()
