"""Fabricated input only. Run beside independent.py."""

import unittest
from itertools import product

import numpy as np

import independent as q


class Witnesses(unittest.TestCase):
    def test_zones(self):
        radius = np.hypot(q.X - 79.5, q.Y - 47.5) / 16
        w = np.zeros_like(q.W)
        w[8:88, 40:120] = True
        for a, b in zip((w, radius <= 0.25, (1.1 <= radius) & (radius <= 1.35), radius <= 1),
                        (q.W, q.C, q.R, q.L), strict=True):
            np.testing.assert_array_equal(a, b)
        trial = q.evaluate(30 + q.T * 1.2 + 4, 1.2, w)
        self.assertAlmostEqual(trial["error"], 0, places=12)
        self.assertAlmostEqual(trial["mae"], 4, places=12)

    def test_missing(self):
        z = 30 + q.T
        a = np.full_like(z, 0.1)
        self.assertTrue(q.valid(z, a).all())
        core = np.flatnonzero(q.C)
        n = len(core) // 10
        a.flat[core[:n]] = 0.0999
        # Reflect only within window to preserve the off-center core.
        a2 = a[::-1, :]
        m1, m2 = q.valid(z, a), q.valid(z, a2)
        for mask in (m1, m2):
            self.assertTrue(q.evaluate(z, 1, mask)["supported"])
        self.assertFalse(q.evaluate(z, 1, m1 & m2)["supported"])
        a.flat[core[n]] = np.nan
        self.assertFalse(q.evaluate(z, 1, q.valid(z, a))["supported"])

    def test_gate(self):
        rows = []
        for s, i in product(q.SEEDS, range(8)):
            gap = q.GATES.get(i, -50)
            ok = q.passed(i, gap, True)
            if i in q.GATES:
                self.assertTrue(ok)
                self.assertFalse(q.passed(i, gap-1e-10, True))
                self.assertFalse(q.passed(i, gap, False))
            else:
                self.assertIsNone(ok)
            rows.append(dict(seed=s, arm=i, mode="free", scope="paired", passed=ok))
        self.assertEqual(q.aggregate(rows, "free", "paired")["wins"], list(q.SEEDS))
        rows[1]["passed"] = False
        self.assertEqual(q.aggregate(rows, "free", "paired")["leave_one_counts"], [3, 2, 2, 2])
        with self.assertRaises(ValueError):
            q.aggregate(rows[:-1], "free", "paired")

    def test_projection(self):
        z = 30 + 1.2 * q.T
        p = np.stack(((q.X - 63.5) * z/96, (q.Y - 47.5) * z/96, z), -1)
        self.assertLess(q.project(p, p, 1.2)["initial_px"], 1e-10)
        with self.assertRaises(ValueError):
            q.project(p, p + [0, 0.1, 0], 1.2)
        self.assertLess(q.inverse_witness()["max_residual_px"], 1e-10)


if __name__ == "__main__":
    unittest.main()
