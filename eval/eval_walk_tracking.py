"""Tracking evaluation on the walking sequences (generator/scene_walk.py): how well does ByteTrack keep one
identity per shoe (or per pair of feet) over time, at 30, 15 and 10 fps?

Inputs per sequence: gt/gt.txt (one track per shoe), gt/gt_pair.txt (one track per walker: the union of
their shoe boxes), meta/frames.jsonl (swing/planted per shoe) and the detections of scripts/detect_walk.py.

Tracker inputs (conditions):
  shoe          the detector's boxes (conf >= --min-conf), as deployed
  shoe_oracle   the true box of every shoe the detector found in that frame (IoU >= 0.5), with the
                detector's confidence: the detector's misses, without its box noise or false positives
  pair_oracle   the walker's true pair box (gt_pair) in every frame where the detector found at least one of
                its shoes: a pair box with the same misses (there is no pair detector; grouping shoes into
                pairs is assumed solved)
  shoe_perfect / pair_perfect   every true box (shoes with visibility >= --min-vis), no misses: the
                tracker's limit on its own

Lower frame rates take every 2nd / 3rd frame. Ground truth boxes with visibility < --min-vis (hidden behind an
occluder or a leg, or mostly outside the image) are ignore regions, as in MOT17: a track on them is not counted
as a false positive, missing them is not a miss.

Metrics: IDF1, MOTA, identity switches (motmetrics), and `one_id80`: the share of walkers' shoe (or pair)
trajectories that keep one tracker identity on >= 80% of their visible frames. Trajectories shorter than
--min-dur seconds are left out of one_id80. Loose shoes on the floor (track id >= 1000) are tracked and
scored in IDF1/MOTA but not in one_id80: they do not move.

Point estimate: mean over detector seeds of the metric pooled over sequences. 95% interval: two-level
bootstrap (seeds, then sequences), as eval/bootstrap_map.py.

    python eval/eval_walk_tracking.py <renders>/walk_v1 --dets <dir> --out <dir>
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import motmetrics as mm
import numpy as np
import supervision as sv
from scipy.optimize import linear_sum_assignment

class ByteTrack(sv.ByteTrack):
    """sv.ByteTrack that returns, for every track updated in this frame, the detection it was associated with.
    sv.ByteTrack.update_with_detections maps tracks back to detections by IoU >= 0.5 between the track's
    Kalman box and the detections; when a shoe changes shape fast (heel lifting: the box grows upward
    within a few frames) the Kalman box lags, and an associated track is dropped from the output."""

    def update(self, xyxy, conf):
        tensors = np.hstack((xyxy, conf[:, None])) if len(conf) else np.zeros((0, 5))
        tracks = self.update_with_tensors(tensors=tensors)
        ids = np.array([t.external_track_id for t in tracks], int)
        boxes = np.array([t.det_tlbr for t in tracks]).reshape(-1, 4)
        return ids, boxes


def _remember_detection(method):
    def wrapped(self, new_track, frame_id):
        method(self, new_track, frame_id)
        self.det_tlbr = new_track.tlbr   # new_track is the detection: its tlbr is the detected box
    return wrapped


from supervision.tracker.byte_tracker.single_object_track import STrack as _STrack  # noqa: E402
_STrack.update = _remember_detection(_STrack.update)
_STrack.re_activate = _remember_detection(_STrack.re_activate)
_activate = _STrack.activate


def _activate_remember(self, kalman_filter, frame_id):
    _activate(self, kalman_filter, frame_id)
    self.det_tlbr = self.tlwh_to_tlbr(self._tlwh)


_STrack.activate = _activate_remember

FPS_STEPS = [60, 30, 15, 10]   # target rates; lower rates take every n-th frame of the rendered rate
COUNT_KEYS = ["idtp", "idfp", "idfn", "num_false_positives", "num_misses", "num_switches", "num_objects",
              "traj", "traj_one_id"]


def iou(a, b):
    """IoU matrix of xyxy boxes a (n, 4) and b (m, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def match(a, b, thr=0.5):
    """Hungarian matching on IoU >= thr; list of (i, j)."""
    m = iou(a, b)
    if m.size == 0:
        return []
    r, c = linear_sum_assignment(-m)
    return [(i, j) for i, j in zip(r, c) if m[i, j] >= thr]


def read_gt(path):
    """{frame: (ids, xyxy, vis)}"""
    rows = defaultdict(list)
    for line in path.read_text().splitlines():
        f, tid, x, y, w, h, _, _, vis = (float(v) for v in line.split(","))
        rows[int(f)].append((int(tid), x, y, x + w, y + h, vis))
    out = {}
    for f, r in rows.items():
        a = np.array(r)
        out[f] = (a[:, 0].astype(int), a[:, 1:5], a[:, 5])
    return out


def read_dets(path):
    rows = defaultdict(list)
    for line in path.read_text().splitlines():
        f, *v = line.split(",")
        rows[int(f)].append([float(x) for x in v])
    return {f: np.array(r) for f, r in rows.items()}


def load_seq(sd):
    walker_of, vis_of = {}, {}
    for line in (sd / "meta" / "frames.jsonl").read_text().splitlines():
        r = json.loads(line)
        walker_of[r["track_id"]] = r["walker"]
        vis_of[(r["frame"] + 1, r["track_id"])] = (1 - r["occlusion"]) * (1 - r["truncation"])
    meta = json.loads((sd / "meta" / "sequence.json").read_text())
    gt = read_gt(sd / "gt" / "gt.txt")
    # visibility from meta: older renders wrote occlusion only into gt.txt, not the part outside the image
    for f, (ids, boxes, _) in gt.items():
        gt[f] = (ids, boxes, np.array([vis_of[(f, int(t))] for t in ids]))
    return {"name": sd.name, "gt": gt, "gt_pair": read_gt(sd / "gt" / "gt_pair.txt"),
            "walker_of": walker_of, "n_frames": meta["frames"], "fps": meta["fps"]}


def tracker_input(seq, dets, cond, f, min_conf, min_vis):
    """(xyxy, conf) for one frame and condition."""
    empty = (np.zeros((0, 4)), np.zeros(0))
    if cond == "pair_perfect":
        p_ids, p_boxes, _ = seq["gt_pair"].get(f, (None, np.zeros((0, 4)), None))
        return p_boxes, np.full(len(p_boxes), 0.9)
    ids, boxes, vis = seq["gt"].get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)))
    if cond.endswith("perfect"):
        keep = vis >= min_vis
        found = {int(t): (b, 0.9) for t, b in zip(ids[keep], boxes[keep])}
    else:
        d = dets.get(f) if dets is not None else None
        d = d[d[:, 4] >= min_conf] if d is not None and len(d) else np.zeros((0, 5))
        if cond == "shoe":
            return (d[:, :4], d[:, 4]) if len(d) else empty
        found = {int(ids[i]): (boxes[i], d[j, 4]) for i, j in match(boxes, d[:, :4])}
    if cond.startswith("shoe"):
        if not found:
            return empty
        return np.array([b for b, _ in found.values()]), np.array([c for _, c in found.values()])
    # pair_oracle: the walker's true pair box whenever at least one of its shoes was found
    conf = {}
    for tid, (_, c) in found.items():
        w = seq["walker_of"].get(tid)
        if w is not None:   # loose shoes are not part of a pair
            conf[w + 1] = max(conf.get(w + 1, 0.0), c)
    p_ids, p_boxes, _ = seq["gt_pair"].get(f, (np.zeros(0, int), np.zeros((0, 4)), None))
    keep = [i for i, pid in enumerate(p_ids) if int(pid) in conf]
    if not keep:
        return empty
    return p_boxes[keep], np.array([conf[int(p_ids[i])] for i in keep])


def run_seq(seq, dets, cond, fps, args):
    step = seq["fps"] // fps
    tracker = ByteTrack(frame_rate=fps, track_activation_threshold=args.track_thresh,
                           lost_track_buffer=args.lost_buffer)
    gt_all = seq["gt_pair"] if cond.startswith("pair") else seq["gt"]
    min_vis = 0.0 if cond.startswith("pair") else args.min_vis   # pair boxes: union of all labelled shoes
    acc = mm.MOTAccumulator(auto_id=True)
    for f in range(1, seq["n_frames"] + 1, step):
        xyxy, conf = tracker_input(seq, dets, cond, f, args.min_conf, args.min_vis)
        h_ids, h_box = tracker.update(xyxy.astype(np.float32), conf.astype(np.float32))
        g_ids, g_box, g_vis = gt_all.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)))
        ign = g_vis < min_vis
        if ign.any() and len(h_box):   # drop tracks that sit on an ignore region
            drop = {j for i, j in match(g_box, h_box) if ign[i]}
            keep = np.array([j not in drop for j in range(len(h_box))], bool)
            h_ids, h_box = h_ids[keep], h_box[keep]
        g_ids, g_box = g_ids[~ign], g_box[~ign]
        dist = 1 - iou(g_box, h_box)
        dist[dist > 0.5] = np.nan
        acc.update(list(g_ids), list(h_ids), dist)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idtp", "idfp", "idfn", "num_false_positives", "num_misses", "num_switches",
                                 "num_objects"], name="s")
    out = {k: int(s[k].iloc[0]) for k in s.columns}
    # one_id80: per moving trajectory, share of its visible frames covered by its most frequent tracker id
    ev = acc.mot_events
    n_vis = ev[ev.Type.isin(["MATCH", "SWITCH", "TRANSFER", "ASCEND", "MISS", "MIGRATE"])].groupby("OId").size()
    m = ev[ev.Type.isin(["MATCH", "SWITCH", "TRANSFER", "ASCEND", "MIGRATE"])]
    dom = m.groupby("OId").HId.agg(lambda h: h.value_counts().iloc[0]) if len(m) else {}
    traj = one = 0
    for oid, n in n_vis.items():
        oid = int(oid)
        moving = cond.startswith("pair") or (seq["walker_of"].get(oid) is not None)
        if not moving or n * step / seq["fps"] < args.min_dur:
            continue
        traj += 1
        one += int(dom.get(oid, 0) >= 0.8 * n) if len(m) else 0
    out.update(traj=traj, traj_one_id=one)
    return out


def detector_recall(seq, dets, conf_thr, min_vis, swing_of):
    """Found / total walker shoes (visibility >= min_vis), split by planted and swing foot, at conf_thr."""
    c = defaultdict(int)
    for f, (ids, boxes, vis) in seq["gt"].items():
        d = dets.get(f)
        d = d[d[:, 4] >= conf_thr][:, :4] if d is not None and len(d) else np.zeros((0, 4))
        found = {i for i, _ in match(boxes, d)}
        for i, tid in enumerate(ids):
            if vis[i] < min_vis or seq["walker_of"].get(int(tid)) is None:
                continue
            k = "swing" if swing_of.get((f - 1, int(tid))) else "planted"
            c[k + "_n"] += 1
            c[k + "_found"] += int(i in found)
    return dict(c)


def job(task):
    sd, model, det_dir, conds, args = task
    seq = load_seq(Path(sd))
    dets = read_dets(Path(det_dir) / model / f"{seq['name']}.txt") if model else None
    rows = []
    for cond in conds:
        for fps in FPS_STEPS:
            if seq["fps"] % fps or fps > seq["fps"]:
                continue
            r = run_seq(seq, dets, cond, fps, args)
            rows.append({"model": model or "-", "seq": seq["name"], "cond": cond, "fps": fps, **r})
    rec = None
    if model:
        swing_of = {}
        for line in (Path(sd) / "meta" / "frames.jsonl").read_text().splitlines():
            r = json.loads(line)
            swing_of[(r["frame"], r["track_id"])] = r["swing"]
        rec = {"model": model, "seq": seq["name"], **detector_recall(seq, dets, args.track_thresh, args.min_vis,
                                                                     swing_of)}
    return rows, rec


def pooled(c):
    """Metrics from summed counts (arrays over the last axis = count keys)."""
    g = dict(zip(COUNT_KEYS, np.moveaxis(c, -1, 0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"IDF1": 2 * g["idtp"] / (2 * g["idtp"] + g["idfp"] + g["idfn"]),
                "MOTA": 1 - (g["num_misses"] + g["num_false_positives"] + g["num_switches"]) / g["num_objects"],
                "IDsw_per_100": 100 * g["num_switches"] / g["num_objects"],
                "one_id80": g["traj_one_id"] / g["traj"]}


def summarize(counts, rng, n_boot):
    """counts: (seeds, seqs, keys). Point = mean over seeds of pooled metric; two-level bootstrap CI."""
    point = {k: float(np.mean(v)) for k, v in pooled(counts.sum(1)).items()}
    n_s, n_q = counts.shape[:2]
    boots = defaultdict(list)
    for _ in range(n_boot):
        s = rng.integers(0, n_s, n_s)
        q = rng.integers(0, n_q, n_q)
        for k, v in pooled(counts[s][:, q].sum(1)).items():
            boots[k].append(np.nanmean(v))
    return {k: (point[k], *np.nanpercentile(boots[k], [2.5, 97.5])) for k in point}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders")
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="p9_4000,mix_p9_4000_cam2_real1000")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--min-conf", type=float, default=0.1)
    ap.add_argument("--track-thresh", type=float, default=0.25)
    ap.add_argument("--lost-buffer", type=int, default=30)
    ap.add_argument("--min-vis", type=float, default=0.25)
    ap.add_argument("--min-dur", type=float, default=0.3)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs = sorted(str(s) for s in Path(args.renders).glob("seq_*") if (s / "meta" / "sequence.json").exists())
    families = args.families.split(",")
    seeds = args.seeds.split(",")
    det_conds = ["shoe", "shoe_oracle", "pair_oracle"]
    tasks = [(s, None, args.dets, ["shoe_perfect", "pair_perfect"], args) for s in seqs]
    tasks += [(s, f"{fam}_s{sd}", args.dets, det_conds, args) for fam in families for sd in seeds for s in seqs]
    rows, recs = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for r, rec in ex.map(job, tasks, chunksize=4):
            rows += r
            if rec:
                recs.append(rec)
    import csv
    with open(out / "per_sequence.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "seq", "cond", "fps", *COUNT_KEYS])
        w.writeheader()
        w.writerows(rows)

    rng = np.random.default_rng(0)
    seq_names = [Path(s).name for s in seqs]
    idx = {(r["model"], r["seq"], r["cond"], r["fps"]): r for r in rows}
    groups = [("perfect", ["-"], ["shoe_perfect", "pair_perfect"])]
    groups += [(fam, [f"{fam}_s{sd}" for sd in seeds], det_conds) for fam in families]
    summary = []
    for fam, models, conds in groups:
        for cond in conds:
            for fps in FPS_STEPS:
                if (models[0], seq_names[0], cond, fps) not in idx:
                    continue
                c = np.array([[[idx[(m, q, cond, fps)][k] for k in COUNT_KEYS] for q in seq_names] for m in models],
                             float)
                res = summarize(c, rng, args.boot)
                summary.append({"detector": fam, "cond": cond, "fps": fps,
                                "trajectories": int(c[0, :, COUNT_KEYS.index("traj")].sum()), **res})
    lines = ["# Tracking on walking sequences (walk_v1)", "",
             f"{len(seqs)} sequences; ByteTrack (supervision {sv.__version__}), activation {args.track_thresh}, "
             f"lost buffer {args.lost_buffer}; detections conf >= {args.min_conf}; ignore regions: shoe "
             f"visibility (occlusion and outside the image) < {args.min_vis}; one_id80 over walkers' trajectories >= {args.min_dur} s. "
             "Point = mean over detector seeds, [95% two-level bootstrap].", "",
             "| detector | input | fps | trajectories | one_id80 | IDF1 | MOTA | ID switches /100 GT |",
             "|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"  # noqa: E731
    for s in summary:
        lines.append(f"| {s['detector']} | {s['cond']} | {s['fps']} | {s['trajectories']} | {fmt(s['one_id80'])} | "
                     f"{fmt(s['IDF1'])} | {fmt(s['MOTA'])} | {s['IDsw_per_100'][0]:.2f} |")
    lines += ["", "## Detector recall on walkers' shoes (conf >= track activation, IoU >= 0.5)", "",
              "| detector | planted | swing |", "|---|---|---|"]
    for fam in families:
        t = defaultdict(int)
        for r in recs:
            if r["model"].startswith(fam + "_s"):
                for k, v in r.items():
                    if k not in ("model", "seq"):
                        t[k] += v
        lines.append(f"| {fam} | {t['planted_found'] / max(1, t['planted_n']):.3f} ({t['planted_n'] // len(seeds)}) | "
                     f"{t['swing_found'] / max(1, t['swing_n']):.3f} ({t['swing_n'] // len(seeds)}) |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
