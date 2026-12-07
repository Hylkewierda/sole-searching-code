"""reid/stills.py on made-up boxes: shoes 60 px wide and 40 px high.

    baselines/.venv/bin/python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from reid.stills import cut_crops, drop_fixed, moments, passages_of

SIZE = [640, 480]
T0 = 1793786400.0                                  # 4 Nov 2026 10:00:00 UTC
LEFT = [100.0, 300.0, 160.0, 340.0, 0.9]
RIGHT = [200.0, 300.0, 260.0, 340.0, 0.9]
THIRD = [400.0, 300.0, 460.0, 340.0, 0.9]
TINY = [300.0, 200.0, 310.0, 210.0, 0.9]           # 10 px high: too small to tell shoes apart
THING = [500.0, 100.0, 560.0, 140.0, 0.6]          # a false box, or a shoe on a shelf


def frame(t, *shoes):
    return {"t": T0 + t, "ref": f"frame_{t}", "shoes": [list(s) for s in shoes]}


class Moments(unittest.TestCase):
    def test_frames_seconds_apart_are_one_moment(self):
        got = moments([frame(0, LEFT), frame(2, LEFT), frame(3, LEFT)])
        self.assertEqual([len(m) for m in got], [3])

    def test_a_long_gap_starts_a_new_moment(self):
        got = moments([frame(0, LEFT), frame(30, LEFT)])
        self.assertEqual([len(m) for m in got], [1, 1])

    def test_frames_are_put_in_time_order_first(self):
        got = moments([frame(30, LEFT), frame(0, LEFT), frame(1, LEFT)])
        self.assertEqual([[f["t"] - T0 for f in m] for m in got], [[0, 1], [30]])


class DropFixed(unittest.TestCase):
    def test_a_box_that_returns_in_many_moments_is_dropped(self):
        ms = [[frame(60 * i, LEFT, THING)] for i in range(10)] + [[frame(600 + 60 * i, RIGHT)] for i in range(90)]
        got = drop_fixed(ms)
        self.assertEqual(sum(THING[:4] == s[:4] for m in got for f in m for s in f["shoes"]), 0)

    def test_a_spot_a_few_walkers_share_is_kept(self):
        ms = [[frame(60 * i, LEFT)] for i in range(2)]
        ms += [[frame(600 + 60 * i, [100.0 + 7 * i, 200.0, 160.0 + 7 * i, 240.0, 0.9])] for i in range(60)]
        got = drop_fixed(ms)
        self.assertEqual(sum(LEFT[:4] == s[:4] for m in got for f in m for s in f["shoes"]), 2)


class Passages(unittest.TestCase):
    def test_a_moment_with_a_pair_gives_a_passage(self):
        got = passages_of([[frame(0, LEFT, RIGHT), frame(1, LEFT, RIGHT)]], SIZE, "in")
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0]["camera"], got[0]["n_frames"], got[0]["max_shoes"]), ("in", 2, 2))
        self.assertEqual((got[0]["t0"], got[0]["t1"]), (T0, T0 + 1))

    def test_the_id_does_not_depend_on_other_moments(self):
        late = [frame(600, LEFT, RIGHT)]
        alone = passages_of([late], SIZE, "out")[0]["id"]
        with_more = passages_of([[frame(0, LEFT)], late], SIZE, "out")[1]["id"]
        self.assertEqual(alone, with_more)

    def test_frames_with_both_shoes_are_picked_over_frames_with_one(self):
        got = passages_of([[frame(0, LEFT), frame(1, LEFT, RIGHT), frame(2, RIGHT)]], SIZE, "in")
        self.assertEqual([f["ref"] for f in got[0]["pick"]], ["frame_1"])

    def test_one_shoe_is_enough_when_no_frame_shows_two(self):
        got = passages_of([[frame(0, LEFT)]], SIZE, "in")
        self.assertEqual(len(got[0]["pick"]), 1)

    def test_a_frame_with_three_shoes_is_counted_but_not_cut(self):
        got = passages_of([[frame(0, LEFT, RIGHT, THIRD), frame(1, LEFT, RIGHT)]], SIZE, "in")
        self.assertEqual(got[0]["max_shoes"], 3)
        self.assertEqual([f["ref"] for f in got[0]["pick"]], ["frame_1"])

    def test_a_moment_with_only_crowded_frames_gives_no_passage(self):
        self.assertEqual(passages_of([[frame(0, LEFT, RIGHT, THIRD)]], SIZE, "in"), [])

    def test_shoes_too_small_to_tell_apart_give_no_passage(self):
        self.assertEqual(passages_of([[frame(0, TINY)]], SIZE, "in"), [])


class Crops(unittest.TestCase):
    def test_only_crops_are_written_never_the_frame(self):
        ps = passages_of([[frame(0, LEFT, RIGHT)]], SIZE, "in")
        with tempfile.TemporaryDirectory() as d:
            cut_crops(ps, lambda ref: Image.new("RGB", SIZE), Path(d))
            files = sorted(Path(d).rglob("*.jpg"))
            self.assertEqual(len(ps[0]["crops"]["D"]), 1)
            self.assertEqual(len(ps[0]["crops"]["A"]), 2)
            self.assertEqual(len(files), 3)
            for f in files:
                with Image.open(f) as crop:
                    self.assertLess(crop.size[0], SIZE[0])
        self.assertNotIn("pick", ps[0])


if __name__ == "__main__":
    unittest.main()
