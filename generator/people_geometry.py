"""Deterministic procedural people; only bpy and Blender's bundled mathutils.

All variation is supplied by the caller. Geometry is background category 0.
The preview and headless generator use this exact implementation.
"""
import math

import bpy
from mathutils import Vector


def loft(name, rings, forward, lateral, material, track, folds=0.0, phase=0.0,
         open_bottom=False):
    """Closed, smoothly shaded elliptical rings in world-space metres."""
    verts, faces = [], []
    segments = 32
    for j, (center, rx, ry) in enumerate(rings):
        for i in range(segments):
            a = 2 * math.pi * i / segments
            # Gentle longitudinal creases and ankle bunching, never random here.
            ripple = folds * (0.45 * math.cos(6 * a + phase)
                              + 0.55 * math.sin(2.4 * j + 2 * a + phase))
            point = center + forward * ((rx + ripple) * math.cos(a))
            point += lateral * ((ry + ripple) * math.sin(a))
            verts.append(tuple(point))
        if j:
            for i in range(segments):
                a = (j - 1) * segments + i
                b = (j - 1) * segments + (i + 1) % segments
                faces.append((a, b, b + segments, a + segments))
    if open_bottom:
        # A narrow fabric edge, not a solid disk sealing the trouser opening.
        start = len(verts)
        center = rings[0][0]
        for i in range(segments):
            verts.append(tuple(center + (Vector(verts[i]) - center) * .97))
        for i in range(segments):
            k = (i + 1) % segments
            faces.append((i, start + i, start + k, k))
    else:
        faces.append(tuple(reversed(range(segments))))
    faces.append(tuple((len(rings) - 1) * segments + i for i in range(segments)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = len(poly.vertices) == 4
    track(ob)
    ob["category_id"] = 0
    return ob


def leg_point(ankle, knee, hip, t):
    """Two straight bones with a short smooth transition at the knee."""
    if t < 0.4:
        return ankle.lerp(knee, t / 0.5)
    if t > 0.6:
        return knee.lerp(hip, (t - 0.5) / 0.5)
    # Quadratic Bezier rounding of the two connected bone segments.
    a, b = ankle.lerp(knee, 0.8), knee.lerp(hip, 0.2)
    u = (t - 0.4) / 0.2
    return a * (1 - u) ** 2 + knee * (2 * u * (1 - u)) + b * u ** 2


# Bare foot in shoe-local metres for a 25 cm foot: (t heel->toe, half height, half width).
# Instep top about 6 cm, ball about 3.5 cm above the sole, as on a real foot.
FOOT_PROFILE = [(0.00, .010, .012), (0.04, .022, .025), (0.15, .027, .030), (0.30, .030, .032),
                (0.45, .026, .036), (0.60, .020, .042), (0.72, .016, .046), (0.82, .012, .045),
                (0.88, .010, .043)]
# Toes from the medial side: (lateral offset, length, radius) for a 25 cm foot.
TOES = [(0.000, .050, .0115), (.020, .040, .0085), (.035, .035, .0078), (.049, .030, .0072),
        (.061, .024, .0066)]


def build_bare_foot(matrix, dims, side, footbed, skin, track, name):
    """A smooth bare foot with five toes standing on the shoe's footbed (open footwear).
    footbed: (heel, ball) heights; the sole of the foot follows the slope between them."""
    fb_heel, fb_ball = footbed

    def bed(t):   # footbed height under position t (0 heel .. 1 toe tip)
        u = min(1.0, max(0.0, (t - 0.25) / 0.45))
        return fb_heel + (fb_ball - fb_heel) * u
    length, width, _ = dims
    foot = 0.90 * length
    heel_x = -0.5 * length + 0.035 * length
    sx, sy = foot / 0.25, min(1.25, max(0.75, (0.85 * width / 2) / 0.047))
    up = (matrix.to_3x3() @ Vector((0, 0, 1))).normalized()
    side_axis = (matrix.to_3x3() @ Vector((0, 1, 0))).normalized()
    # medial (big toe) side: -y for a left shoe, +y for a right shoe
    medial = -1.0 if side == "L" else 1.0
    rings = []
    for t, rz, ry in FOOT_PROFILE:
        local = Vector((heel_x + t * foot, medial * 0.004 * sy * t, bed(t) + rz - 0.003))
        rings.append((matrix @ local, rz, ry * sy))
    loft(f"foot_{name}", rings, up, side_axis, skin, track)
    toe_base = heel_x + 0.82 * foot
    y0 = medial * 0.030 * sy
    for k, (off, tl, r) in enumerate(TOES):
        y = y0 - medial * off * sy
        tl, r = tl * sx, r * min(sx, 1.1)
        fan = -medial * 0.05 * k        # small toes splay towards the lateral side
        pts = [(0.0, r * .9), (0.45, r), (0.85, r * .85), (1.0, r * .35)]
        rings = []
        for u, rr in pts:
            local = Vector((toe_base + u * tl, y + fan * u * tl, fb_ball + r - 0.002))
            rings.append((matrix @ local, rr, rr))
        loft(f"toe_{name}{k}", rings, up, side_axis, skin, track)


def build_person(feet, center, heading, hip_h, idx, style, cloth, skin, shirt,
                 sock, track, params):
    """Anatomical silhouettes without a simulation, rig or external assets.
    feet: (matrix, dims, side) or (matrix, dims, side, shoe_type, footbed_m); any type other
    than "closed" gets a bare foot with toes and no sock."""
    fwd = Vector((math.cos(heading), math.sin(heading), 0))
    lat = Vector((-math.sin(heading), math.cos(heading), 0))
    base = Vector((center[0], center[1], 0))
    for foot in feet:
        matrix, dims, side = foot[:3]
        shoe_type, footbed = (foot[3], foot[4]) if len(foot) > 3 else ("closed", (0.0, 0.0))
        if not isinstance(footbed, (tuple, list)):
            footbed = (footbed, footbed)
        bare = shoe_type != "closed"
        length, width, height = dims
        if bare:
            # Anatomical ankle above the footbed; the bare foot fills the open shoe.
            ankle = matrix @ Vector((-0.20 * length, 0, footbed[0] + 0.062))
            build_bare_foot(matrix, dims, side, footbed, skin, track, f"{idx}{side}")
        else:
            # Ankle joint remains anatomical for high boots; their shaft hides the shin.
            ankle = matrix @ Vector((-0.20 * length, 0, min(0.095, 0.90 * height)))
        hip = base + lat * (0.09 if side == "L" else -0.09) + Vector((0, 0, hip_h))
        knee = ankle.lerp(hip, 0.5) + fwd * params["knee_bend_m"]
        suffix = f"{idx}{side}"
        # Shin, calf, knee and thigh use different front/back and lateral radii.
        skin_profile = [(0.0, .031, .026), (.05, .033, .027), (.16, .045, .036),
                        (.30, .055, .044), (.42, .048, .042), (.50, .050, .045),
                        (.58, .053, .048), (.75, .075, .063), (1., .088, .074)]
        rings = [(leg_point(ankle, knee, hip, t), rx, ry) for t, rx, ry in skin_profile]
        rings.insert(0, (ankle - Vector((0, 0, .035)), .030, .025))
        loft(f"shin_{suffix}", rings, fwd, lat, skin, track)
        if params["sock_height_m"] > 0 and not bare:
            sock_top = min(params["sock_height_m"] / (hip - ankle).length, .32)
            rings = []
            for t in (0., sock_top * .4, sock_top * .85, sock_top * .97, sock_top):
                rx = .034 + .08 * t
                rings.append((leg_point(ankle, knee, hip, t), rx, rx * .85))
            rings.insert(0, (ankle - Vector((0, 0, .03)), .034, .028))
            loft(f"sock_{suffix}", rings, fwd, lat, sock, track)

        if style == "shorts":
            profile = [(.56, .077, .071), (.575, .079, .073), (.65, .081, .075),
                       (.82, .089, .080), (1., .100, .087)]
            rings = [(leg_point(ankle, knee, hip, t), rx, ry) for t, rx, ry in profile]
        else:
            wide = style == "wide_trousers"
            hem = params["hem_overlap_m"]
            bottom = ankle - Vector((0, 0, hem))
            bottom.z = max(bottom.z, .025)
            cuff = (.070 if wide else .048)
            # Increase clearance for broad shoe collars, but do not engulf the toe.
            cuff = max(cuff, min(width * .42, .065))
            profile = [(0., cuff), (.012, cuff + .002), (.04, cuff + .004),
                       (.08, cuff + .006), (.17, .074 if wide else .059),
                       (.30, .082 if wide else .065), (.42, .076 if wide else .059),
                       (.50, .075 if wide else .058), (.60, .079 if wide else .065),
                       (.78, .092 if wide else .082), (1., .102)]
            rings = []
            for t, radius in profile:
                point = leg_point(ankle, knee, hip, t)
                point += (bottom - ankle) * max(0, 1 - t / .17)
                rings.append((point, radius, radius * .88))
        loft(f"trousers_{suffix}", rings, fwd, lat, cloth, track,
             folds=params["fold_amplitude_m"], phase=params["fold_phase_rad"], open_bottom=True)

    if not params.get("rounded_torso", True):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(center[0], center[1], hip_h + .3))
        ob = bpy.context.object
        ob.name = f"torso_{idx}"
        ob.scale = (.22, .38, .65)
        ob.rotation_euler = (0, 0, heading)
        ob.data.materials.append(shirt)
        track(ob)
        ob["category_id"] = 0
        return {"style": style, "geometry": "articulated", **params}
    # A rounded pelvis bridges both legs; shirt overlaps it without a box silhouette.
    pelvis = [(hip_h - .13, .095, .153), (hip_h - .09, .116, .17),
              (hip_h + .01, .116, .18), (hip_h + .09, .10, .16)]
    loft(f"pelvis_{idx}", [(base + Vector((0, 0, z)), rx, ry) for z, rx, ry in pelvis],
         fwd, lat, cloth, track)
    torso = [(hip_h + .01, .120, .183), (hip_h + .025, .123, .185),
             (hip_h + .13, .117, .166), (hip_h + .26, .13, .183),
             (hip_h + .40, .141, .205), (hip_h + .48, .125, .214),
             (hip_h + .53, .102, .183), (hip_h + .58, .065, .077)]
    loft(f"torso_{idx}", [(base + Vector((0, 0, z)), rx, ry) for z, rx, ry in torso],
         fwd, lat, shirt, track, folds=params["fold_amplitude_m"] * .5)
    if params.get("upper_body", True):
        neck_head = [(hip_h + .54, .051, .048), (hip_h + .65, .051, .048),
                     (hip_h + .68, .060, .061), (hip_h + .72, .087, .074),
                     (hip_h + .81, .094, .078), (hip_h + .88, .065, .059),
                     (hip_h + .91, .015, .015)]
        loft(f"head_{idx}", [(base + fwd * .018 + Vector((0, 0, z)), rx, ry)
                             for z, rx, ry in neck_head], fwd, lat, skin, track)
        for sign in (-1, 1):
            arm = [(hip_h - .045, .255, .038), (hip_h + .03, .26, .047),
                   (hip_h + .14, .265, .054), (hip_h + .26, .255, .063),
                   (hip_h + .39, .22, .072), (hip_h + .46, .19, .072)]
            loft(f"sleeve_{idx}_{sign}",
                 [(base + lat * (sign * offset) + fwd * .018 + Vector((0, 0, z)), r, r)
                  for z, offset, r in arm], fwd, lat, shirt, track)
            hand = [(hip_h - .18, .015), (hip_h - .16, .038),
                    (hip_h - .09, .038), (hip_h - .035, .029)]
            loft(f"hand_{idx}_{sign}",
                 [(base + lat * (sign * .255) + fwd * .018 + Vector((0, 0, z)), r, r * .6)
                  for z, r in hand], fwd, lat, skin, track)
    return {"style": style, "geometry": "articulated", **params}
