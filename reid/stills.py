"""Passages from single frames of two real low cameras (research question 4, real test), so they can be matched by
hand (reid/match_tool.py) and scored (reid/real_eval.py) like the passages of reid/clips.py. For cameras that keep no
clips but save a few frames each time something moves: too few frames to track, enough to cut crops.

Per camera, frames in time order ({"t": seconds, "ref": anything that finds the frame, "shoes": detector boxes}):
  1. moments: frames at most GAP seconds apart are one walker going past;
  2. drop_fixed: boxes that return at one spot in at least FIXED_SHARE of the moments are things, not walkers;
  3. passages_of: shoes below MIN_SHOE px are dropped, because nobody can tell them apart. Frames with more than two
     shoes show two people, so they are counted (max_shoes) but not cut; a moment with nothing else gives no passage.
     Frames with both shoes go first, at most K of them, because crop D is the pair;
  4. cut_crops: crop A (every shoe) and crop D (the pair with the hem) with reid/crops.py, the same rules as on the
     renders. Only crops are written, never a whole frame.

Passage ids come from the time of the passage, so labels stay valid when more days are added.
"""

from datetime import datetime, timezone

import numpy as np

from reid.crops import crop_boxes

GAP = 4.0           # s between two frames of one walker
FIXED_SHARE = 0.05  # share of the moments in which a spot returns before it counts as a thing
SPOT_IOU = 0.5
MIN_SHOE = 20       # px high, as for countable shoes
K = 5


def moments(frames):
    frames = sorted(frames, key=lambda f: f["t"])
    out = []
    for f in frames:
        if out and f["t"] - out[-1][-1]["t"] <= GAP:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def _ious(box, boxes):
    """Intersection over union of one box with an array of boxes."""
    w = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    h = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


def drop_fixed(ms):
    """Moments without the boxes at spots that return in FIXED_SHARE of the moments. A walker's feet land anywhere
    along the route, so one spot only returns that often when something stays there."""
    spots = np.zeros((0, 4))
    seen, where = [], {}
    for i, m in enumerate(ms):
        for j, f in enumerate(m):
            for k, s in enumerate(f["shoes"]):
                near = np.flatnonzero(_ious(s, spots) >= SPOT_IOU) if len(spots) else []
                if len(near):
                    n = int(near[0])
                else:
                    n = len(seen)
                    spots = np.vstack([spots, s[:4]])
                    seen.append(set())
                seen[n].add(i)
                where[(i, j, k)] = n
    fixed = {n for n, s in enumerate(seen) if len(s) >= FIXED_SHARE * len(ms)}
    return [[{**f, "shoes": [s for k, s in enumerate(f["shoes"]) if where[(i, j, k)] not in fixed]}
             for j, f in enumerate(m)] for i, m in enumerate(ms)]


def passages_of(ms, size, camera):
    out = []
    for m in ms:
        fr = [{**f, "shoes": [s for s in f["shoes"] if s[3] - s[1] >= MIN_SHOE]} for f in m]
        fr = [f for f in fr if f["shoes"]]
        usable = [f for f in fr if len(f["shoes"]) <= 2]
        if not usable:
            continue
        pool = [f for f in usable if len(f["shoes"]) == 2] or usable
        pick = [pool[round(j)] for j in np.linspace(0, len(pool) - 1, min(K, len(pool)))]
        t0 = fr[0]["t"]
        utc = datetime.fromtimestamp(t0, timezone.utc)
        out.append({"id": f"{camera}_{utc:%Y%m%dT%H%M%S}_{utc.microsecond // 1000:03d}", "camera": camera,
                    "t0": t0, "t1": fr[-1]["t"], "start": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
                    "n_frames": len(fr), "max_shoes": max(len(f["shoes"]) for f in fr), "size": size,
                    "pick": [{"ref": f["ref"], "shoes": [s[:4] for s in f["shoes"]]} for f in pick]})
    return out


def cut_crops(passages, image_of, root):
    """Crop A and crop D of the picked frames. image_of(ref) gives the frame as a PIL image."""
    for p in passages:
        p["crops"] = {"A": [], "D": []}
        d = root / p["camera"] / p["id"]
        d.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(p["pick"]):
            img = image_of(f["ref"])
            cb = crop_boxes(f["shoes"], img.width, img.height)
            img.crop(cb["D"]).save(d / f"D_{k}.jpg", quality=90)
            p["crops"]["D"].append(f"{p['camera']}/{p['id']}/D_{k}.jpg")
            for j, b in enumerate(cb["A"]):
                if b[2] - b[0] >= 4 and b[3] - b[1] >= 4:
                    img.crop(b).save(d / f"A_{k}_{j}.jpg", quality=90)
                    p["crops"]["A"].append(f"{p['camera']}/{p['id']}/A_{k}_{j}.jpg")
        del p["pick"]
