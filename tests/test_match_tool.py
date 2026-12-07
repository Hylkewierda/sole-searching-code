"""The order of the exit passages in reid/match_tool.py.

    baselines/.venv/bin/python -m unittest discover tests
"""

import unittest

from reid.match_tool import blind, spread


class Spread(unittest.TestCase):
    QUERIES = [{"id": f"out_{i:03d}"} for i in range(50)]

    def test_every_passage_stays(self):
        self.assertEqual(sorted(q["id"] for q in spread(self.QUERIES)), [q["id"] for q in self.QUERIES])

    def test_the_first_ones_are_not_the_first_in_time(self):
        self.assertNotEqual(spread(self.QUERIES)[:10], self.QUERIES[:10])

    def test_the_order_is_the_same_after_a_restart(self):
        self.assertEqual(spread(self.QUERIES), spread(self.QUERIES))


class Blind(unittest.TestCase):
    GALLERY = [{"id": f"in_{i:03d}", "t0": float(i)} for i in range(50)]

    def order(self):
        return [g["order"] for g in blind([dict(g) for g in self.GALLERY])]

    def test_every_passage_gets_its_own_place(self):
        self.assertEqual(sorted(self.order()), list(range(50)))

    def test_the_places_do_not_follow_the_time(self):
        self.assertNotEqual(self.order(), sorted(self.order()))
        self.assertNotEqual(self.order(), sorted(self.order(), reverse=True))

    def test_the_places_are_the_same_after_a_restart(self):
        self.assertEqual(self.order(), self.order())


if __name__ == "__main__":
    unittest.main()
