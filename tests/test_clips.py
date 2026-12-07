"""reid/clips.py on made-up boxes: shoes 60 px wide and 40 px high, ground line at y = 340.

    baselines/.venv/bin/python -m unittest discover tests
"""

import math
import unittest

from reid.clips import OneWalkerTracker, drop_standing, group, one_walker, passages_of, pose_group

SIZE = [640, 480]
FPS = 30
PLANTED = [100.0, 300.0, 160.0, 340.0, 0.9]
IN_THE_AIR = [150.0, 220.0, 210.0, 260.0, 0.9]    # 40 px above the box of the planted foot
FAR_AHEAD = [240.0, 300.0, 300.0, 340.0, 0.9]     # 80 px ahead of it: two shoe heights
THING = [500.0, 100.0, 560.0, 140.0, 0.6]         # a false box, or a shoe on the floor


def person(left, right, conf=0.9):
    """17 keypoints, only the ankles seen, at (x, y) or None."""
    kp = [[0.0, 0.0, 0.0] for _ in range(17)]
    for k, ankle in ((15, left), (16, right)):
        if ankle:
            kp[k] = [*ankle, conf]
    return kp


def foot(i, offset, cycle=30, stance=18, speed=5.0, lift=80.0):
    """Box of one foot in frame i: it stands still for `stance` frames, then swings a stride ahead through the air."""
    k, phase = divmod(i + offset, cycle)
    stride = cycle * speed
    x, y = k * stride, 0.0
    if phase >= stance:
        swing = (phase - stance) / (cycle - stance)
        x, y = x + swing * stride, lift * math.sin(math.pi * swing)
    return [x, 300.0 - y, x + 60.0, 340.0 - y, 0.9]


def walk(frames=70):
    """The boxes per frame of one walker crossing the view, feet half a cycle apart."""
    return [[foot(i, 0), foot(i, 15)] for i in range(frames)]


def passages(frames):
    tracker = OneWalkerTracker()
    for i, shoes in enumerate(drop_standing(frames, FPS)):
        tracker.step(i / FPS, (0, i), one_walker(shoes))
    tracker.close()
    return passages_of(tracker.done, SIZE, "in")


class OneWalker(unittest.TestCase):
    def test_foot_in_the_air_is_paired_with_the_planted_foot(self):
        self.assertEqual(one_walker([PLANTED, IN_THE_AIR]), [[PLANTED[:4], IN_THE_AIR[:4]]])

    def test_feet_a_long_stride_apart_are_paired(self):
        self.assertEqual(one_walker([PLANTED, FAR_AHEAD]), [[PLANTED[:4], FAR_AHEAD[:4]]])

    def test_a_frame_without_shoes_has_no_group(self):
        self.assertEqual(one_walker([]), [])

    def test_a_whole_walk_is_one_passage(self):
        self.assertEqual(len(passages(walk())), 1)

    def test_every_crop_of_a_walk_shows_both_feet(self):
        (p,) = passages(walk())
        self.assertEqual([len(f["shoes"]) for f in p["pick"]], [2] * 5)

    def test_a_walk_stays_one_passage_when_only_the_far_foot_shows(self):
        frames = [[foot(i, 0)] if i % 30 < 15 else [foot(i, 15)] for i in range(70)]
        self.assertEqual(len(passages(frames)), 1)

    def test_a_pause_longer_than_the_gap_starts_a_new_passage(self):
        pause = [[] for _ in range(30)]
        self.assertEqual(len(passages(walk(40) + pause + walk(40))), 2)


class Standing(unittest.TestCase):
    def test_a_box_that_stays_in_one_spot_is_dropped(self):
        frames = [[THING, s] for s in [foot(i, 0) for i in range(60)]]
        self.assertEqual(drop_standing(frames, FPS), [[foot(i, 0)] for i in range(60)])

    def test_a_planted_foot_is_kept(self):
        frames = [[PLANTED] for _ in range(30)]
        self.assertEqual(drop_standing(frames, FPS), frames)

    def test_a_spot_used_twice_with_time_between_is_kept(self):
        frames = [[PLANTED] for _ in range(20)] + [[] for _ in range(100)] + [[PLANTED] for _ in range(20)]
        self.assertEqual(drop_standing(frames, FPS), frames)

    def test_a_walk_past_a_standing_thing_keeps_its_passage(self):
        (p,) = passages([shoes + [THING] for shoes in walk()])
        self.assertEqual([len(f["shoes"]) for f in p["pick"]], [2] * 5)


class PoseGroup(unittest.TestCase):
    def test_a_stride_too_long_for_distance_stays_a_pair(self):
        shoes = [PLANTED, FAR_AHEAD]
        self.assertEqual(len(group(shoes)), 2)
        self.assertEqual(pose_group(shoes, [person((130, 310), (270, 310))]), [[s[:4] for s in shoes]])

    def test_shoes_side_by_side_of_two_people_stay_apart(self):
        a, b = PLANTED, [170.0, 300.0, 230.0, 340.0, 0.9]
        self.assertEqual(len(group([a, b])), 1)
        groups = pose_group([a, b], [person((130, 310), None), person(None, (200, 310))])
        self.assertEqual(sorted(groups), [[a[:4]], [b[:4]]])

    def test_an_unsure_or_far_ankle_claims_nothing(self):
        self.assertEqual(pose_group([PLANTED], [person((130, 310), None, conf=0.1)]), [[PLANTED[:4]]])
        self.assertEqual(pose_group([PLANTED, THING], [person((300, 50), None)]), [[PLANTED[:4]], [THING[:4]]])

    def test_leftovers_go_through_the_rest_rule(self):
        close = [170.0, 300.0, 230.0, 340.0, 0.9]
        self.assertEqual(len(pose_group([PLANTED, close], [], group)), 1)


if __name__ == "__main__":
    unittest.main()
