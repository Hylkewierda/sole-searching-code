"""The checks on the real re-identification result in reid/real_checks.py.

    baselines/.venv/bin/python -m unittest discover tests
"""

import unittest

import numpy as np

from reid.real_checks import auroc, nearby, paired_gap, precision_at, rank_of


class RankOf(unittest.TestCase):
    def test_the_highest_score_comes_first(self):
        self.assertEqual(rank_of(["a", "b", "c"], {"b"}, np.array([0.1, 0.9, 0.5])), (0, 3))

    def test_the_rank_counts_the_wrong_passages_above_the_correct_one(self):
        self.assertEqual(rank_of(["a", "b", "c"], {"a"}, np.array([0.1, 0.9, 0.5])), (2, 3))

    def test_a_walker_cut_into_pieces_counts_once(self):
        self.assertEqual(rank_of(["a", "b", "c"], {"a", "c"}, np.array([0.1, 0.9, 0.5])), (1, 2))

    def test_no_correct_passage_gives_nothing(self):
        self.assertIsNone(rank_of(["a", "b"], {"z"}, np.array([0.1, 0.9])))


class Nearby(unittest.TestCase):
    GALLERY = [{"id": str(i), "t0": 60.0 * i, "t1": 60.0 * i + 1} for i in range(40)]
    QUERY = {"t0": 60.0 * 30}

    def ids(self, match, minutes):
        return [p["id"] for p in nearby(self.QUERY, match, self.GALLERY, minutes)]

    def test_keeps_the_passages_around_the_correct_one(self):
        self.assertEqual(self.ids({"10"}, 2), ["8", "9", "10", "11", "12"])

    def test_nothing_after_the_exit(self):
        self.assertEqual(self.ids({"29"}, 3), ["26", "27", "28", "29"])

    def test_several_correct_passages_widen_the_range(self):
        self.assertEqual(self.ids({"10", "12"}, 1), ["9", "10", "11", "12", "13"])


class PairedGap(unittest.TestCase):
    def test_one_run_against_itself_gives_no_gap(self):
        a = np.random.default_rng(0).random((1, 40))
        self.assertEqual(paired_gap(a, a, np.random.default_rng(1), 200), (0.0, 0.0, 0.0))

    def test_seed_noise_widens_the_interval_around_zero(self):
        a = np.random.default_rng(0).random((5, 40))
        gap, lo, hi = paired_gap(a, a, np.random.default_rng(1), 200)
        self.assertEqual(gap, 0.0)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_a_steady_gap_on_noisy_queries_is_clear(self):
        b = np.random.default_rng(0).random((1, 40))
        gap, lo, hi = paired_gap(b + 0.1, b, np.random.default_rng(1), 200)
        self.assertAlmostEqual(gap, 0.1)
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.1)

    def test_conditions_may_have_a_different_number_of_runs(self):
        a = np.ones((5, 10))
        b = np.zeros((1, 10))
        self.assertEqual(paired_gap(a, b, np.random.default_rng(1), 50), (1.0, 1.0, 1.0))


class OpenSet(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])), 1.0)
        self.assertEqual(auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])), 0.0)
        self.assertEqual(auroc(np.array([1.0]), np.array([1.0])), 0.5)

    def test_precision_looks_at_the_most_confident_share(self):
        best = np.array([0.9, 0.8, 0.2, 0.1])
        self.assertEqual(precision_at(best, np.array([True, False, True, True]), 0.5), 0.5)


if __name__ == "__main__":
    unittest.main()
