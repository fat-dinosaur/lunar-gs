"""相关和右投影支撑的人工小例。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score344 as s


class Score(unittest.TestCase):
    def test_tied_and_flat(self):
        x = np.array([4, 1, 2, 2, 4])
        np.testing.assert_equal(s.mean_rank(x), [4.5, 1., 2.5, 2.5, 4.5])
        self.assertAlmostEqual(s.spearman(x, -x), -1.)
        self.assertIsNone(s.spearman(x, np.zeros_like(x)))

    def test_right(self):
        values = np.array([[0., 2., 6., 10., 12.]])
        good = np.array([[True, True, True, False, True]])
        d = np.array([[1., 0., .5, .5, 0.]])
        right, support = s.sample_right(values, good, d, np.ones_like(good))
        np.testing.assert_equal(support, [[False, True, True, False, True]])
        np.testing.assert_equal(right[support], [2., 4., 12.])
        d[0, 3] = 1.
        _, support = s.sample_right(values, good, d, np.ones_like(good))
        self.assertTrue(support[0, 3])

    def test_fixed_penalty(self):
        class Reference:
            z = np.ones((2, 6))
        mask = np.ones((2, 6), bool)
        z = np.ones((2, 6))
        z[0, 5] = 1.5
        p = dict(alpha=np.ones_like(z), z=z)
        p["alpha"][1, 0] = 0.
        costs = s.losses(Reference, p, mask)
        np.testing.assert_equal(costs["x4f"], [0., 500., 1000., 0.])
        self.assertEqual(costs["fine"].sum(), 1500.)


if __name__ == "__main__":
    unittest.main()
