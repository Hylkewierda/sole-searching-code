"""The first sites of the rendered passages, for the learning curve of reid/train.py --sites.

    baselines/.venv/bin/python -m unittest discover tests
"""

import unittest

from reid.data import first_sites


class FirstSites(unittest.TestCase):
    PASSAGES = [{"site": s, "uid": f"{s}_{i}"} for s in (3, 1, 2, 7) for i in range(2)]

    def sites(self, n, skip=0):
        return sorted({p["site"] for p in first_sites(self.PASSAGES, n, skip)})

    def test_keeps_the_lowest_sites(self):
        self.assertEqual(self.sites(2), [1, 2])

    def test_keeps_every_passage_of_a_site(self):
        self.assertEqual(len(first_sites(self.PASSAGES, 2)), 4)

    def test_a_small_set_lies_inside_a_larger_one(self):
        small = {p["uid"] for p in first_sites(self.PASSAGES, 1)}
        self.assertLessEqual(small, {p["uid"] for p in first_sites(self.PASSAGES, 3)})

    def test_skip_takes_the_next_sites(self):
        self.assertEqual(self.sites(2, skip=2), [3, 7])

    def test_groups_with_their_own_skip_share_no_site(self):
        self.assertFalse(set(self.sites(2)) & set(self.sites(2, skip=2)))

    def test_no_number_keeps_everything(self):
        self.assertEqual(first_sites(self.PASSAGES, None), self.PASSAGES)


if __name__ == "__main__":
    unittest.main()
