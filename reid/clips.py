"""Passages from the clips of two real low cameras (research question 4, real test), so they can be matched by
hand (reid/match_tool.py) and scored (reid/real_eval.py) like the rendered passages.

Per camera, clips in time order, every frame goes through:
  1. the shoe detector (YOLO weights);
  2. grouping: shoe boxes closer than GROUP_X x the shoe height side by side (and GROUP_Y x apart in height)
     are paired, nearest first, at most two shoes per walker;
  3. a simple overlap tracker on the group boxes (intersection over the smaller box). At 30 fps the box around the pair moves smoothly (29 Oct),
     so box overlap is enough; tracks go on across clips that follow each other within CLIP_GAP seconds.
     Pieces of one walker are joined afterwards (stitch): one piece right after the other, or two side by side;
  4. a passage = a track of at least MIN_FRAMES frames whose box moves at least MIN_MOVE x its width (standing
     things drop out). K frames spread over it are cut into crop A (every shoe) and crop D (the pair with the
     hem) with reid/crops.py, the same rules as on the renders.

With --one-walker (people walk past one at a time, as in the volunteer session) steps 2 and 3 are simpler, because
pairing by distance fails on a walk: a foot in the air or a long stride falls outside GROUP_X and GROUP_Y, and the
walker falls apart into pieces (reid/check_pairing.py). What stays in one spot is dropped (drop_standing), every other
shoe in the frame is the walker's (one_walker), and a passage ends after MAX_GAP without shoes (OneWalkerTracker).

Only crops and boxes are written, never a whole frame. Detections are cached per clip, so a restart skips the
detector for clips that are done. Clip start times come from the sidecar JSON of pi-agent/capture.py
(recorded_at), else from the file name (20261103T150000Z.mp4, UTC).

    python -m reid.clips --camera in <clips_in> --camera out <clips_out> --weights <best.pt> --out <dir> [--one-walker]

<dir>/passages.json lists the passages; crops are in <dir>/crops/<camera>/<passage>/. Real crops stay local
(not in git, not published).
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reid.crops import crop_boxes

GROUP_X, GROUP_Y = 1.5, 0.5
OVERLAP_MIN = 0.3
MAX_GAP = 0.5     # s without the walker before a track ends
CLIP_GAP = 1.0    # s between clips across which tracks go on
STITCH_GAP = 0.7  # s between two pieces of one walker
MIN_FRAMES = 8
MIN_MOVE = 0.5
STAND_S = 1.5     # s in one spot: about twice as long as a foot stays planted while walking
SPOT_IOU = 0.5
K = 5
EDGE = 2          # px: frames whose pair box touches the image edge are cut only if nothing else is left
ANKLES = (15, 16) # COCO keypoints: left and right ankle
KP_CONF = 0.3     # keypoints below this are not used
POSE_REACH = 1.0  # shoe heights between an ankle and a shoe box it can claim


def clip_start(path):
    side = path.with_suffix(".json")
    if side.exists():
        meta = json.loads(side.read_text())
        if "recorded_at" in meta:
            return datetime.fromisoformat(meta["recorded_at"]).timestamp(), meta.get("fps")
    m = re.search(r"(\d{8})T?(\d{6})Z?", path.stem)
    if not m:
        raise SystemExit(f"no start time for {path}: no sidecar JSON and no YYYYMMDDTHHMMSSZ in the name")
    t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return t.timestamp(), None


def frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        yield i, bgr
        i += 1
    cap.release()


def detect_clip(model, path, cache, conf, imgsz, batch=16):
    """Shoe boxes per frame of one clip (cached): {"size": [w, h], "fps": float, "boxes": [[[x1, y1, x2, y2,
    conf], ...] per frame]}."""
    if cache.exists():
        return json.loads(cache.read_text())
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    keep = [k for k, n in model.names.items() if n == "shoe"] or None
    boxes, buf, size = [], [], None

    def flush():
        for r in model.predict(buf, conf=conf, imgsz=imgsz, classes=keep, verbose=False):
            boxes.append([[*map(float, b), float(c)] for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())])
        buf.clear()

    for _, bgr in frames(path):
        size = [bgr.shape[1], bgr.shape[0]]
        buf.append(bgr)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    out = {"size": size, "fps": fps, "boxes": boxes}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def group(shoes):
    """Shoes of one walker in one frame: close shoes are paired greedily, nearest first, at most two per walker
    (a union of everything close merged walkers that walk side by side). Unpaired shoes stay alone."""
    cand = []
    for i in range(len(shoes)):
        for j in range(i + 1, len(shoes)):
            a, b = shoes[i], shoes[j]
            h = max(a[3] - a[1], b[3] - b[1])
            dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
            if dx <= GROUP_X * h and dy <= GROUP_Y * h:
                cand.append((np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / h, i, j))
    used, groups = set(), []
    for _, i, j in sorted(cand):
        if i not in used and j not in used:
            used |= {i, j}
            groups.append([shoes[i][:4], shoes[j][:4]])
    return groups + [[s[:4]] for k, s in enumerate(shoes) if k not in used]


def one_walker(shoes):
    """Shoes of one frame when people walk past one at a time (volunteer session): all of them are that walker's,
    however far apart the feet are. Someone else walking through shows up as max_shoes > 2 on the passage."""
    return [[s[:4] for s in shoes]] if shoes else []


def ankle_distance(shoe, x, y):
    """Distance from a keypoint to a shoe box, in shoe heights; 0 inside the box."""
    return np.hypot(max(shoe[0] - x, 0.0, x - shoe[2]), max(shoe[1] - y, 0.0, y - shoe[3])) / (shoe[3] - shoe[1])


def pose_group(shoes, people, rest=None, kp_conf=KP_CONF):
    """Shoes of one frame paired through a pose model: every ankle claims the nearest shoe box within POSE_REACH shoe
    heights, nearest first, and the shoes of one person form a group. people: 17 COCO keypoints [x, y, conf] per
    person. Shoes no ankle claims stay alone, or go through `rest` (a rule like group) with the other leftovers."""
    cand = []
    for p, kp in enumerate(people):
        for a in ANKLES:
            x, y, c = kp[a]
            if c < kp_conf:
                continue
            for i, s in enumerate(shoes):
                d = ankle_distance(s, x, y)
                if d <= POSE_REACH:
                    cand.append((d, p, a, i))
    ankles, owner = set(), {}
    for _, p, a, i in sorted(cand):
        if (p, a) not in ankles and i not in owner:
            ankles.add((p, a))
            owner[i] = p
    groups = [[shoes[i][:4] for i in owner if owner[i] == p] for p in sorted(set(owner.values()))]
    left = [s for i, s in enumerate(shoes) if i not in owner]
    return groups + (rest(left) if rest else [[s[:4]] for s in left])


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h, 1e-9)


def drop_standing(frames, fps):
    """Boxes per frame without what stays in one spot for STAND_S or longer (false boxes, things on the floor), which
    one_walker() would otherwise add to the walker. A spot ends after MAX_GAP without a box, so a walker who steps
    where someone stood earlier is kept."""
    spots = []
    for i, shoes in enumerate(frames):
        for k, s in enumerate(shoes):
            spot = next((p for p in spots if (i - p["last"]) / fps <= MAX_GAP and iou(p["box"], s) >= SPOT_IOU), None)
            if spot is None:
                spot = {"box": s, "first": i, "hits": []}
                spots.append(spot)
            spot["last"] = i
            spot["hits"].append((i, k))
    drop = {h for p in spots if (p["last"] - p["first"]) / fps >= STAND_S for h in p["hits"]}
    return [[s for k, s in enumerate(shoes) if (i, k) not in drop] for i, shoes in enumerate(frames)]


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def overlap(a, b):
    """Intersection over the smaller box, so one shoe still matches the box of the pair it came from."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])), 1e-9)


class Tracker:
    def __init__(self):
        self.active, self.done = [], []

    def step(self, t, ref, groups):
        for tr in self.active:   # predicted box: last box moved by the last step
            last = tr["frames"][-1]["box"]
            prev = tr["frames"][-2]["box"] if len(tr["frames"]) > 1 else last
            tr["pred"] = [2 * a - b for a, b in zip(last, prev)]
        boxes = [union(g) for g in groups]
        pairs = sorted(((overlap(tr["pred"], b), ti, gi) for ti, tr in enumerate(self.active)
                        for gi, b in enumerate(boxes)), reverse=True)
        used_t, used_g = set(), set()
        for v, ti, gi in pairs:
            if v < OVERLAP_MIN or ti in used_t or gi in used_g:
                continue
            used_t.add(ti), used_g.add(gi)
            self.active[ti]["frames"].append({"t": t, "ref": ref, "box": boxes[gi], "shoes": groups[gi]})
        for gi, b in enumerate(boxes):
            if gi not in used_g:
                self.active.append({"frames": [{"t": t, "ref": ref, "box": b, "shoes": groups[gi]}]})
        self.expire(t)

    def expire(self, t):
        keep = []
        for tr in self.active:
            (keep if t - tr["frames"][-1]["t"] <= MAX_GAP else self.done).append(tr)
        self.active = keep

    def close(self):
        self.done += self.active
        self.active = []


class OneWalkerTracker(Tracker):
    """Every frame with shoes goes to the running track, however far the box jumps when a foot shows or hides, until
    MAX_GAP without shoes. For one_walker() groups."""

    def step(self, t, ref, groups):
        self.expire(t)
        if groups:
            if not self.active:
                self.active.append({"frames": []})
            self.active[0]["frames"].append({"t": t, "ref": ref, "box": union(groups[0]), "shoes": groups[0]})


def near(a, b):
    h = max(a[3] - a[1], b[3] - b[1])
    return (max(0.0, max(a[0], b[0]) - min(a[2], b[2])) <= GROUP_X * h
            and max(0.0, max(a[1], b[1]) - min(a[3], b[3])) <= GROUP_Y * h)


def stitch(tracks):
    """Join pieces of one walker: a track that starts within STITCH_GAP s after another ends, near where that
    one would be by then; or two tracks side by side in most of their shared frames with at most two shoes
    together (one walker split in two groups, not two walkers side by side). Shoes of a shared frame are pooled."""
    tracks = sorted(tracks, key=lambda tr: tr["frames"][0]["t"])
    parent = list(range(len(tracks)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, a in enumerate(tracks):
        fa, by_t = a["frames"], {f["t"]: f for f in a["frames"]}
        for j in range(i + 1, len(tracks)):
            fb = tracks[j]["frames"]
            if fb[0]["t"] - fa[-1]["t"] > STITCH_GAP:
                break
            gap = fb[0]["t"] - fa[-1]["t"]
            if gap >= 0:
                last, prev = fa[-1]["box"], fa[-2]["box"] if len(fa) > 1 else fa[-1]["box"]
                steps = gap / max(fa[-1]["t"] - fa[-2]["t"], 1e-3) if len(fa) > 1 else 0
                pred = [l + steps * (l - p) for l, p in zip(last, prev)]
                ok = near(pred, fb[0]["box"])
            else:
                shared = [f for f in fb if f["t"] in by_t]
                ok = len(shared) >= 3 and np.mean([near(by_t[f["t"]]["box"], f["box"]) and
                                                   len(by_t[f["t"]]["shoes"]) + len(f["shoes"]) <= 2
                                                   for f in shared]) >= 0.6
            if ok:
                parent[root(j)] = root(i)
    merged = {}
    for i, tr in enumerate(tracks):
        for f in tr["frames"]:
            m = merged.setdefault(root(i), {}).setdefault(f["t"], {"t": f["t"], "ref": f["ref"], "shoes": []})
            m["shoes"] += [s for s in f["shoes"] if s not in m["shoes"]]
    out = []
    for frs in merged.values():
        fr = [frs[t] for t in sorted(frs)]
        for f in fr:
            f["box"] = union(f["shoes"])
        out.append({"frames": fr})
    return out


def passages_of(tracks, size, camera):
    w, h = size
    out = []
    for tr in sorted(stitch(tracks), key=lambda tr: tr["frames"][0]["t"]):
        fr = tr["frames"]
        if len(fr) < MIN_FRAMES:
            continue
        cx = [(f["box"][0] + f["box"][2]) / 2 for f in fr]
        cy = [(f["box"][1] + f["box"][3]) / 2 for f in fr]
        width = np.median([f["box"][2] - f["box"][0] for f in fr])
        if np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]) < MIN_MOVE * width:
            continue
        inside = [i for i, f in enumerate(fr) if f["box"][0] > EDGE and f["box"][1] > EDGE
                  and f["box"][2] < w - EDGE and f["box"][3] < h - EDGE]
        two = [i for i in inside if len(fr[i]["shoes"]) == 2]
        pool = two if len(two) >= K else inside if inside else list(range(len(fr)))
        pick = sorted({pool[round(j)] for j in np.linspace(0, len(pool) - 1, min(K, len(pool)))})
        out.append({"id": f"{camera}_{len(out):05d}", "camera": camera, "t0": fr[0]["t"], "t1": fr[-1]["t"],
                    "start": datetime.fromtimestamp(fr[0]["t"]).isoformat(timespec="seconds"),
                    "n_frames": len(fr), "max_shoes": max(len(f["shoes"]) for f in fr),
                    "dx": round(cx[-1] - cx[0], 1), "size": size,
                    "frames": [{"t": round(f["t"], 3), "box": [round(v, 1) for v in f["box"]],
                                "shoes": [[round(v, 1) for v in s] for s in f["shoes"]]} for f in fr],
                    "pick": [{"ref": fr[i]["ref"], "shoes": fr[i]["shoes"]} for i in pick]})
    return out


def cut_crops(passages, clips, root):
    """Second pass over the clips: crop A (each shoe) and D (pair + hem) of the picked frames only."""
    from PIL import Image
    want = {}
    for p in passages:
        p["crops"] = {"A": [], "D": []}
        for k, f in enumerate(p["pick"]):
            want.setdefault(tuple(f["ref"]), []).append((p, k, f["shoes"]))
    for ci, path in enumerate(clips):
        refs = {r[1] for r in want if r[0] == ci}
        if not refs:
            continue
        for i, bgr in frames(path):
            if i not in refs:
                continue
            img = Image.fromarray(bgr[:, :, ::-1])
            for p, k, shoes in want[(ci, i)]:
                cb = crop_boxes(shoes, img.width, img.height)
                d = root / p["camera"] / p["id"]
                d.mkdir(parents=True, exist_ok=True)
                img.crop(cb["D"]).save(d / f"D_{k}.jpg", quality=90)
                p["crops"]["D"].append(f"{p['camera']}/{p['id']}/D_{k}.jpg")
                for j, b in enumerate(cb["A"]):
                    if b[2] - b[0] >= 4 and b[3] - b[1] >= 4:
                        img.crop(b).save(d / f"A_{k}_{j}.jpg", quality=90)
                        p["crops"]["A"].append(f"{p['camera']}/{p['id']}/A_{k}_{j}.jpg")
    for p in passages:
        del p["pick"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", nargs=2, action="append", metavar=("NAME", "CLIPS"), required=True,
                    help="camera name (e.g. in, out) and a folder of clips (.mp4/.h264) or one clip; repeat")
    ap.add_argument("--weights", type=Path, required=True, help="YOLO shoe detector")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fps", type=float, help="frame rate if neither the sidecar nor the container says it")
    ap.add_argument("--one-walker", action="store_true", help="people walk past one at a time: see one_walker()")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    rule, make_tracker = (one_walker, OneWalkerTracker) if args.one_walker else (group, Tracker)
    passages = []
    for camera, src in args.camera:
        src = Path(src)
        clips = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix in (".mp4", ".h264", ".mkv"))
        starts = [clip_start(c) for c in clips]
        order = sorted(range(len(clips)), key=lambda i: starts[i][0])
        clips, starts = [clips[i] for i in order], [starts[i] for i in order]
        tracker, end, size = make_tracker(), None, None
        for ci, (path, (t0, side_fps)) in enumerate(zip(clips, starts)):
            det = detect_clip(model, path, args.out / "detections" / camera / f"{path.stem}.json", args.conf, args.imgsz)
            fps = side_fps or args.fps or det["fps"]
            if not fps:
                raise SystemExit(f"no frame rate for {path}: pass --fps")
            if end is not None and t0 - end > CLIP_GAP:
                tracker.close()
            size = det["size"]
            boxes = drop_standing(det["boxes"], fps) if args.one_walker else det["boxes"]
            for i, shoes in enumerate(boxes):
                tracker.step(t0 + i / fps, (ci, i), rule(shoes))
            end = t0 + len(det["boxes"]) / fps
            print(f"{camera} {path.name}: {len(det['boxes'])} frames, {sum(map(bool, det['boxes']))} with shoes")
        tracker.close()
        ps = passages_of(tracker.done, size, camera)
        cut_crops(ps, clips, args.out / "crops")
        print(f"{camera}: {len(ps)} passages")
        passages += ps
    (args.out / "passages.json").write_text(json.dumps(passages, indent=1))


if __name__ == "__main__":
    main()
