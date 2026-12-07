"""Weighing the time between entrance and exit into the similarity, reid/real_time.py.

    baselines/.venv/bin/python -m unittest discover tests
"""

import unittest

import numpy as np

from reid.real_time import best_weight, time_ranks, with_time


def passage(id_, minutes_before_exit, exit_t0=6000.0):
    t0 = exit_t0 - 60 * minutes_before_exit
    return {"id": id_, "t0": t0, "t1": t0 + 1}


class WithTime(unittest.TestCase):
    QUERY = {"id": "q", "t0": 6000.0, "t1": 6001.0}

    def test_every_minute_costs_the_weight(self):
        cands = [passage("a", 10), passage("b", 20)]
        np.testing.assert_allclose(with_time(np.array([0.5, 0.5]), self.QUERY, cands, 0.01), [0.4, 0.3])

    def test_no_weight_keeps_the_similarity(self):
        cands = [passage("a", 10), passage("b", 20)]
        np.testing.assert_allclose(with_time(np.array([0.5, 0.7]), self.QUERY, cands, 0.0), [0.5, 0.7])

    def test_an_entrance_after_the_exit_can_never_win(self):
        cands = [passage("a", 10), passage("late", -5)]
        scores = with_time(np.array([0.1, 0.9]), self.QUERY, cands, 0.0)
        self.assertEqual(scores[1], -np.inf)
        self.assertEqual(scores[0], 0.1)


class TimeRanks(unittest.TestCase):
    def setUp(self):
        self.gallery = [passage("old", 50), passage("new", 5)]
        self.query = {"id": "q", "t0": 6000.0, "t1": 6001.0}
        self.index = {"old": 0, "new": 1, "q": 2}
        # old looks a little more like the query than new does
        self.feats = np.array([[1.0, 0.0], [0.9, np.sqrt(1 - 0.81)], [1.0, 0.0]])
        self.ok = np.array([True, True, True])

    def rank(self, per_minute):
        pick = lambda q, m: self.gallery  # noqa: E731
        r, n = time_ranks([(self.query, {"new"})], pick, self.feats, self.ok, self.index, per_minute)
        return int(r[0]), int(n[0])

    def test_without_time_the_more_similar_old_passage_wins(self):
        self.assertEqual(self.rank(0.0), (1, 2))

    def test_with_time_the_recent_passage_overtakes_it(self):
        self.assertEqual(self.rank(0.01), (0, 2))


class BestWeight(unittest.TestCase):
    def test_takes_the_highest_place_one(self):
        self.assertEqual(best_weight({0.0: 0.5, 0.001: 0.7, 0.01: 0.6}), 0.001)

    def test_a_tie_goes_to_the_smaller_weight(self):
        self.assertEqual(best_weight({0.0: 0.5, 0.002: 0.7, 0.001: 0.7}), 0.001)


if __name__ == "__main__":
    unittest.main()
