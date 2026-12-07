"""Realistic distractors: downloaded animal/litter/street models plus procedural leaves.

Used by scene_v1.py when `distractors.mode: assets`. Models come from
generator/fetch_distractors.py (assets/distractors/<category>/<id>/*.glb|*.gltf).
They are loaded once as hidden templates (posed, joined, decimated, sole on z = 0)
and instanced per scene with linked mesh data. Distractors keep category_id 0, so
they never get a label, but they do occlude shoes in the instance map.
"""

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

LEAF_COLORS = [(0.45, 0.22, 0.04), (0.60, 0.35, 0.06), (0.30, 0.15, 0.04), (0.25, 0.35, 0.08),
               (0.65, 0.18, 0.04), (0.55, 0.45, 0.12), (0.20, 0.12, 0.05)]


def _uniform(rng, lo_hi):
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _import_joined(path, name, max_faces):
    """Import a glTF/glb, bake armature poses and transforms into one mesh object."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    materials = []
    for o in new:
        if o.type != "MESH":
            continue
        mesh = bpy.data.meshes.new_from_object(o.evaluated_get(depsgraph), depsgraph=depsgraph)
        mesh.transform(o.matrix_world)
        offset = len(materials)
        materials += list(mesh.materials)
        for p in mesh.polygons:
            p.material_index += offset
        bm.from_mesh(mesh)
        bpy.data.meshes.remove(mesh)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    data = bpy.data.meshes.new(f"tmpl_{name}")
    bm.to_mesh(data)
    bm.free()
    for m in materials:
        data.materials.append(m)
    ob = bpy.data.objects.new(f"tmpl_{name}", data)
    bpy.context.scene.collection.objects.link(ob)
    if len(data.polygons) > max_faces:
        mod = ob.modifiers.new("decimate", "DECIMATE")
        mod.ratio = max_faces / len(data.polygons)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        low = bpy.data.meshes.new_from_object(ob.evaluated_get(depsgraph), depsgraph=depsgraph)
        ob.modifiers.clear()
        ob.data = low
        bpy.data.meshes.remove(data)
        low.name = f"tmpl_{name}"
    return ob


def load_distractor_models(root, categories, max_faces=80000, exclude=()):
    """Returns {category: [template objects]}; templates are hidden, centred on x/y,
    resting on z = 0, with their size in ob['dims']."""
    models = {}
    for cat in categories:
        folder = Path(root) / cat
        if not folder.is_dir():
            continue
        for d in sorted(p for p in folder.iterdir() if p.is_dir() and p.name not in exclude):
            f = next(iter(sorted(d.glob("*.glb")) + sorted(d.glob("*.gltf"))), None)
            if f is None:
                continue
            ob = _import_joined(f, f"d_{cat}_{d.name}", max_faces)
            if not ob.data.vertices:
                bpy.data.objects.remove(ob, do_unlink=True)
                continue
            co = np.empty(len(ob.data.vertices) * 3)
            ob.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            lo, hi = co.min(0), co.max(0)
            ob.data.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
            ob["dims"] = list(hi - lo)
            ob["asset_id"] = d.name
            ob["category_id"] = 0
            ob.hide_render = True
            models.setdefault(cat, []).append(ob)
    return models


def _leaf(rng, name, size):
    """Curled leaf: a lens-shaped grid bent across and along its midrib."""
    width = size * _uniform(rng, [0.35, 0.7])
    curl, bend = _uniform(rng, [-4, 8]) / size, _uniform(rng, [-3, 3]) / size
    nu, nv = 12, 6
    bm = bmesh.new()
    rows = []
    for i in range(nu + 1):
        u = i / nu
        half = width / 2 * math.sin(math.pi * u) ** 0.8
        row = []
        for j in range(nv + 1):
            y = (2 * j / nv - 1) * half
            x = (u - 0.5) * size
            row.append(bm.verts.new((x, y, curl * y * y + bend * x * x)))
        rows.append(row)
    for a, b in zip(rows, rows[1:]):
        for j in range(nv):
            bm.faces.new((a[j], b[j], b[j + 1], a[j + 1]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    data = bpy.data.meshes.new(name)
    bm.to_mesh(data)
    bm.free()
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    sol = ob.modifiers.new("solidify", "SOLIDIFY")
    sol.thickness = 0.0006
    return ob


def add_asset_distractors(scene, rng, cfg, models, hfov, taken, plain_material):
    """Place real distractor models (and procedural leaves) in front of the camera.
    Returns metadata per distractor."""
    dc = cfg["distractors"]
    weights = {c: w for c, w in dc["category_weights"].items() if w > 0 and (c == "leaf" or models.get(c))}
    cats = list(weights)
    p = np.array([weights[c] for c in cats], dtype=float)
    air = dc.get("airborne", {})
    n = int(rng.integers(dc["count"][0], dc["count"][1] + 1))
    placed = []
    # (position, radius) of everything standing on the floor: people's feet and the
    # distractors placed so far, so a dog never stands inside a crate
    occupied = [(t, dc.get("min_gap_m", 0.35)) for t in taken]
    for i in range(n):
        cat = cats[rng.choice(len(cats), p=p / p.sum())]
        size = _uniform(rng, dc["size_range_m"][cat])
        radius = 0.0 if cat == "leaf" else size / 2
        for _ in range(20):
            d = _uniform(rng, dc["distance_m"])
            b = _uniform(rng, [-hfov * 0.65, hfov * 0.65])
            pos = (d * math.sin(b), d * math.cos(b))
            if all(math.dist(pos, t) > r + radius for t, r in occupied):
                break
        if radius > 0:
            occupied.append((pos, radius))
        airborne = cat in air.get("categories", []) and rng.random() < air.get("probability", 0.0)
        if cat == "leaf":
            k = int(rng.integers(dc["leaves_per_cluster"][0], dc["leaves_per_cluster"][1] + 1))
            for j in range(k):
                leaf_size = size if j == 0 else _uniform(rng, dc["size_range_m"]["leaf"])
                ob = _leaf(rng, f"distractor_{i}_leaf{j}", leaf_size)
                spread = 0.25 if airborne else 0.15
                ob.location = (pos[0] + _uniform(rng, [-spread, spread]), pos[1] + _uniform(rng, [-spread, spread]),
                               _uniform(rng, air["height_m"]) if airborne else 0.002)
                ob.rotation_euler = ((_uniform(rng, [0, 2 * math.pi]), _uniform(rng, [0, 2 * math.pi]), 0)
                                     if airborne else (_uniform(rng, [-0.2, 0.2]), _uniform(rng, [-0.2, 0.2]), 0))
                ob.rotation_euler[2] = _uniform(rng, [0, 2 * math.pi])
                color = LEAF_COLORS[rng.integers(len(LEAF_COLORS))]
                color = tuple(min(1.0, c * _uniform(rng, [0.7, 1.3])) for c in color)
                scene.track(ob, plain_material(f"distractor_{i}_leaf{j}", color, _uniform(rng, [0.4, 0.8])))
            placed.append({"category": "leaf", "id": "procedural", "count": k, "airborne": airborne,
                           "distance_m": round(math.hypot(*pos), 2)})
            continue
        tmpl = models[cat][rng.integers(len(models[cat]))]
        scale = size / max(tmpl["dims"])
        ob = tmpl.copy()                       # linked mesh data, own transform
        ob.name = f"distractor_{i}"
        ob.hide_render = False
        bpy.context.scene.collection.objects.link(ob)
        ob.scale = (scale,) * 3
        yaw = _uniform(rng, [0, 2 * math.pi])
        if airborne:
            ob.rotation_euler = (_uniform(rng, [0, 2 * math.pi]), _uniform(rng, [0, 2 * math.pi]), yaw)
            z = _uniform(rng, air["height_m"])
        else:
            ob.rotation_euler = (0, 0, yaw)
            z = 0.0
        ob.location = (pos[0], pos[1], z)
        ob["category_id"] = 0
        scene.track(ob)
        placed.append({"category": cat, "id": tmpl["asset_id"], "size_m": round(size, 3), "airborne": airborne,
                       "distance_m": round(math.hypot(*pos), 2), "name": ob.name, "position": [pos[0], pos[1]]})
    return placed


def add_occluders(scene, rng, cfg, models, shoes, plain_material):
    """Put distractors on the line of sight from the camera (near the origin, looking
    along +Y) to a shoe, so that they partly hide it: a cat walking past in front of the
    feet, a bag or leaves blowing through. Animals stand broadside to the line of sight.
    Returns metadata per occluder; the resulting shoe occlusion is measured after rendering."""
    oc = cfg["distractors"]["occluders"]
    dc = cfg["distractors"]
    weights = {c: w for c, w in oc["category_weights"].items() if w > 0 and (c == "leaf" or models.get(c))}
    cats = list(weights)
    p = np.array([weights[c] for c in cats], dtype=float)
    targets = [s for s in shoes if oc["shoe_distance_m"][0] <= s["object"].matrix_world.translation.length
               <= oc["shoe_distance_m"][1]]
    placed = []
    n = int(rng.integers(oc["count"][0], oc["count"][1] + 1))
    for i in range(min(n, len(targets))):
        shoe = targets[rng.integers(len(targets))]
        sp = shoe["object"].matrix_world.translation
        dist = math.hypot(sp.x, sp.y)
        direction = (sp.x / dist, sp.y / dist)
        across = (-direction[1], direction[0])
        cat = cats[rng.choice(len(cats), p=p / p.sum())]
        size = _uniform(rng, dc["size_range_m"][cat])
        # between the camera and the shoe, never touching either of them
        lo = max(oc["fraction"][0] * dist, oc["min_camera_distance_m"] + size / 2)
        hi = min(oc["fraction"][1] * dist, dist - size / 2 - 0.05)
        if hi <= lo:
            continue
        d = _uniform(rng, [lo, hi])
        shift = _uniform(rng, oc["lateral_shift"]) * size   # how much of the shoe stays visible
        pos = (direction[0] * d + across[0] * shift, direction[1] * d + across[1] * shift)
        name = f"occluder_{i}"
        if cat == "leaf":
            k = int(rng.integers(dc["leaves_per_cluster"][0], dc["leaves_per_cluster"][1] + 1))
            for j in range(k):
                ob = _leaf(rng, f"{name}_leaf{j}", _uniform(rng, dc["size_range_m"]["leaf"]))
                ob.location = (pos[0] + _uniform(rng, [-0.06, 0.06]), pos[1] + _uniform(rng, [-0.06, 0.06]),
                               _uniform(rng, [0.005, 0.12]))
                ob.rotation_euler = (_uniform(rng, [0, 2 * math.pi]), _uniform(rng, [0, 2 * math.pi]),
                                     _uniform(rng, [0, 2 * math.pi]))
                color = LEAF_COLORS[rng.integers(len(LEAF_COLORS))]
                scene.track(ob, plain_material(f"{name}_leaf{j}", color, _uniform(rng, [0.4, 0.8])))
            placed.append({"category": "leaf", "id": "procedural", "count": k, "airborne": True,
                           "distance_m": round(d, 2), "role": "occluder", "target": shoe["name"]})
            continue
        tmpl = models[cat][rng.integers(len(models[cat]))]
        scale = size / max(tmpl["dims"])
        ob = tmpl.copy()
        ob.name = name
        ob.hide_render = False
        bpy.context.scene.collection.objects.link(ob)
        ob.scale = (scale,) * 3
        sight = math.atan2(direction[1], direction[0])
        # long horizontal axis across the line of sight (broadside), either way round
        yaw = sight + (math.pi / 2 if tmpl["dims"][0] >= tmpl["dims"][1] else 0.0)
        yaw += math.pi * int(rng.integers(2)) + _uniform(rng, [-0.3, 0.3])
        air = dc.get("airborne", {})
        airborne = cat in air.get("categories", []) and rng.random() < air.get("probability", 0.0)
        if airborne:
            ob.rotation_euler = (_uniform(rng, [0, 2 * math.pi]), _uniform(rng, [0, 2 * math.pi]), yaw)
            z = _uniform(rng, [0.01, 0.15])
        else:
            ob.rotation_euler = (0, 0, yaw)
            z = 0.0
        ob.location = (pos[0], pos[1], z)
        ob["category_id"] = 0
        scene.track(ob)
        placed.append({"category": cat, "id": tmpl["asset_id"], "size_m": round(size, 3), "airborne": airborne,
                       "distance_m": round(d, 2), "role": "occluder", "target": shoe["name"], "name": ob.name})
    return placed
