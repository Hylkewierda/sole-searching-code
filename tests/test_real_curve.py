"""Which models belong to a point of the learning curve in reid/real_curve.py.

    baselines/.venv/bin/python -m unittest discover tests
"""

import unittest
from pathlib import Path

from reid.real_curve import weights


class Weights(unittest.TestCase):
    def folder(self, point):
        return weights(Path("models"), "A", point)[0].parent

    def test_all_sites_are_the_first_models(self):
        self.assertEqual(self.folder("60"), Path("models/reid_v1/m3_A_s0"))

    def test_the_first_sites_keep_their_name(self):
        self.assertEqual(self.folder("8"), Path("models/reid_v1_sites/m3_A_n8_s0"))

    def test_a_later_group_names_its_skip(self):
        self.assertEqual(self.folder("8+16"), Path("models/reid_v1_sites/m3_A_n8k16_s0"))

    def test_every_seed_has_a_model(self):
        self.assertEqual(len(weights(Path("models"), "A", "8+16")), 5)


if __name__ == "__main__":
    unittest.main()
