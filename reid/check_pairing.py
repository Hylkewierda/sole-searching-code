"""How well reid/clips.py keeps the shoes of one walker together, measured on the walking renders
(generator/scene_walk.py), where every shoe has a known owner. No images are read.

    python -m reid.check_pairing <renders>/walk_v1 [--dets <detections>/walk_v1/<model>] [--one-walker] [--loose]
                                 [--poses <poses>/walk_v1/<model> [--pose-rest]]

Boxes: the ground truth of the walkers' shoes, plus the loose shoes in the scene with --loose, or the detections
of scripts/detect_walk.py with --dets (loose shoes and false boxes then come with them). Sequences with one walker
and with two or three walkers are reported apart. Per sequence group: passages per walker, and what the frames
picked for the crops show: the right pair, one shoe, something that is no walker's shoe, or two walkers. With ground
truth boxes and the rule by distance also per frame: are the two shoes of a walker paired, not paired, or paired
with someone else?

--poses pairs through the keypoints of scripts/pose_walk.py instead of by distance (reid.clips.pose_group); with
--pose-rest the shoes no ankle claims still go through the rule by distance. It also reports per frame how many people
the pose model finds against the walkers with a shoe in view.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from reid.clips import (OneWalkerTracker, Tracker, drop_standing, group, iou, near, one_walker, passages_of,
                        pose_group)

SIZE = [640, 480]
MATCH_IOU = 0.5
PERSON_CONF = 0.25


def load(sd, dets, loose):
    """Sequence meta, shoes with a box per frame, and the boxes the pipeline gets per frame."""
    meta = json.loads((sd / "meta" / "sequence.json").read_text())
    truth = defaultdict(list)
    for line in (sd / "meta" / "frames.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["labeled"]:
            truth[r["frame"]].append(r)
    boxes = defaultdict(list)
    if dets is None:
        for f, rs in truth.items():
            boxes[f] = [[float(v) for v in r["box_px"]] + [1.0] for r in rs if loose or r["walker"] is not None]
    else:
        for line in (dets / f"{sd.name}.txt").read_text().splitlines():
            f, *v = line.split(",")
            if float(v[4]) >= 0.25:   # default of reid.clips
                boxes[int(f) - 1].append([float(x) for x in v])
    return meta, truth, boxes


def owner(box, shoes):
    """(walker, shoe) of the shoe this box covers; None if it covers no walker's shoe."""
    best = max(shoes, key=lambda r: iou(box, r["box_px"]), default=None)
    if best is None or best["walker"] is None or iou(box, best["box_px"]) < MATCH_IOU:
        return None
    return best["walker"], best["track_id"]


def kind(pick, truth):
    owners = [owner(s, truth[pick["ref"][1]]) for s in pick["shoes"]]
    known = [o for o in owners if o]
    if len({o[0] for o in known}) > 1:
        return "two walkers"
    if len(known) < len(owners):
        return "not a walker's shoe"
    return "right pair" if len({o[1] for o in known}) == 2 else "one shoe"


def tally(table, shoes, groups):
    """Every walker with both shoes in this frame: what did the groups do with them?"""
    of_box = {tuple(b): g for g in groups for b in g}
    feet = defaultdict(list)
    for r in shoes:
        if r["walker"] is not None:
            feet[r["walker"]].append(r)
    for w, rs in feet.items():
        if len(rs) != 2:
            continue
        ga, gb = (of_box[tuple(float(v) for v in r["box_px"])] for r in rs)
        out = "paired right" if ga is gb else "paired with someone else" if len(ga) + len(gb) > 2 else "not paired"
        table["one walker in view" if len(feet) == 1 else "two or more walkers in view"][out] += 1
        if any(near(a["box_px"], b["box_px"]) for a in rs for v, bs in feet.items() if v != w for b in bs):
            table["another walker within pairing distance"][out] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("renders", type=Path)
    ap.add_argument("--dets", type=Path)
    ap.add_argument("--loose", action="store_true")
    ap.add_argument("--one-walker", action="store_true")
    ap.add_argument("--poses", type=Path)
    ap.add_argument("--pose-rest", action="store_true")
    args = ap.parse_args()
    rule, make_tracker = (one_walker, OneWalkerTracker) if args.one_walker else (group, Tracker)
    picks, count, table = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    people_found = defaultdict(Counter)
    for sd in sorted(args.renders.glob("seq_*")):
        meta, truth, boxes = load(sd, args.dets, args.loose)
        tag = "1 walker" if len(meta["walkers"]) == 1 else "2-3 walkers"
        tracker = make_tracker()
        frames = [boxes[f] for f in range(meta["frames"])]
        people = None
        if args.poses:
            people = [[p["kp"] for p in ps if p["conf"] >= PERSON_CONF]
                      for ps in json.loads((args.poses / f"{sd.name}.json").read_text())]
        for f, shoes in enumerate(drop_standing(frames, meta["fps"]) if args.one_walker else frames):
            if people is None:
                groups = rule(shoes)
            else:
                groups = pose_group(shoes, people[f], group if args.pose_rest else None)
                walkers = {r["walker"] for r in truth[f] if r["walker"] is not None}
                if walkers:
                    found = len(people[f])
                    people_found[min(len(walkers), 3)]["right" if found == len(walkers)
                                                       else "too few" if found < len(walkers) else "too many"] += 1
                    people_found[min(len(walkers), 3)]["nobody" ] += found == 0
            tracker.step(f / meta["fps"], (0, f), groups)
            if args.dets is None and not args.loose and not args.one_walker:
                tally(table, truth[f], groups)
        tracker.close()
        ps = passages_of(tracker.done, SIZE, "in")
        seen = Counter()
        for p in ps:
            ks = [kind(f, truth) for f in p["pick"]]
            picks[tag].update(ks)
            count[tag]["passages"] += 1
            count[tag]["passages with the right pair in every crop"] += all(k == "right pair" for k in ks)
            seen.update({o[0] for f in p["pick"] for s in f["shoes"] if (o := owner(s, truth[f["ref"][1]]))})
        visible = Counter(r["walker"] for rs in truth.values() for r in {x["walker"]: x for x in rs}.values()
                          if r["walker"] is not None)
        for w, n in visible.items():
            if n >= 8:
                count[tag]["walkers"] += 1
                count[tag]["walkers in exactly one passage"] += seen[w] == 1
                count[tag]["walkers in no passage"] += seen[w] == 0
    for tag in sorted(count):
        c, total = count[tag], sum(picks[tag].values())
        print(f"{tag}: {c['walkers']} walkers -> {c['passages']} passages; in exactly one passage "
              f"{c['walkers in exactly one passage']}, in none {c['walkers in no passage']}; "
              f"right pair in every crop {c['passages with the right pair in every crop']} passages")
        print("  crops: " + ", ".join(f"{k} {v / total:.0%}" for k, v in picks[tag].most_common()))
    for scene, c in sorted(table.items()):
        total = sum(c.values())
        print(f"frames, {scene} (n = {total}): " + ", ".join(f"{k} {v / total:.0%}" for k, v in c.most_common()))
    for n, c in sorted(people_found.items()):
        total = c["right"] + c["too few"] + c["too many"]
        print(f"people found, {n}{'+' if n == 3 else ''} walkers with a shoe in view (n = {total}): "
              + ", ".join(f"{k} {c[k] / total:.0%}" for k in ("right", "too few", "too many", "nobody")))


if __name__ == "__main__":
    main()
