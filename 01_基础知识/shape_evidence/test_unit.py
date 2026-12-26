"""Analytic tests with no E016 samples. Run directly from this directory."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
from fractions import Fraction
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"01_基础知识"), str(ROOT/"05_算法代码")]

import numpy as np
import guarded_relief as guard
from shape_evidence import estimate
from shape_evidence.support import X, Y, U, T, J, B, continuous, shapes

Z = (2*(X-16)+Y-16)/64


class Unit(unittest.TestCase):
    def test_full(self):
        lo, hi = np.full_like(Z, -4), np.full_like(Z, 4)
        mixed = estimate(Z, lo, hi)
        self.assertEqual(mixed.candidates, 264600)
        self.assertEqual(mixed.signs, (-1, 1))
        self.assertEqual(mixed.guaranteed_fraction, 0)
        self.assertTrue(np.array_equal(mixed.height_m, Z))
        for sign in (1, -1):
            a, b = (Z, hi) if sign == 1 else (lo, Z)
            rec = estimate(Z, a, b)
            self.assertEqual(rec.candidates, 132300)
            self.assertEqual(rec.signs, (sign,))
            self.assertEqual(rec.guaranteed_fraction, Fraction(99, 460))
            m = estimate(Z, a, b, family="marginal")
            self.assertEqual(m.guaranteed_fraction, Fraction(121, 920))

    def test_singleton(self):
        field = 12*np.clip(13-np.maximum(abs(X-15), abs(Y-17)), 0, 11)
        field += 2*np.maximum(0, 6-np.sqrt((X-16)**2+(Y-18)**2).astype(int))
        for sign in (1, -1):
            h = Z+sign*field/64
            for family in ("box", "signed", "annulus", "registered", "marginal"):
                r = estimate(Z, h, h, family=family)
                self.assertTrue(np.array_equal(h, r.height_m))
                if r.candidates:
                    self.assertIn((sign, (15, 17), (1, 13, 2, 12, 1, 1, 6)), r.compatible())
                    self.assertEqual(r.guaranteed_fraction, 1)
            # One strictly open forbidden gap at the peak leaves the hull unchanged.
            z, t = (Z*T).astype(np.int64), (h*T).astype(np.int64)
            y, x = 17, 15
            val = int(t[y, x])
            a, b = t.copy(), t.copy()
            a[y, x] -= 1
            b[y, x] += 1
            holes = [(y, x, ((val-1, val-1), (val+1, val+1)))]
            with self.assertRaisesRegex(ValueError, "empty registered"):
                shapes(z, a, b, holes)
            holes = [(y, x, ((val-1, val), (val+1, val+1)))]
            self.assertTrue(shapes(z, a, b, holes).mask.any())
            # Outward to the next tick removes the old exact boundary.
            a[y, x] = val+1
            with self.assertRaises(ValueError):
                shapes(z, a, b)

    def test_slope(self):
        h = Z+np.where(X < 16, .0625, -.03125)
        out = estimate(Z, h, h, family="box")
        self.assertTrue(guard.verify_optimum(out.height_m, Z, h, h, name="direct1"))
        self.assertTrue(np.array_equal(out.height_m, h))
        with self.assertRaises(ValueError):
            estimate(Z, h, h, family="signed")
        z = (Z*T).astype(np.int64)
        a = z + U
        b = np.full_like(z, 4*T)
        r = continuous(z, a, b, "signed")
        self.assertTrue((r.dh[0] == B*abs(J-16) - 2*U*(J-16)).all())
        with self.assertRaises(ValueError):
            estimate(Z, a/T, b/T, family="annulus")
        with self.assertRaises(ValueError):
            estimate(Z, Z, Z)
        self.assertIsNone(estimate(Z, Z, Z, family="annulus").guaranteed_fraction)

    def test_invalid(self):
        for bad in (Z+1e-14, Z+np.nan, Z+5, Z[:, :1]):
            with self.assertRaises(ValueError):
                estimate(Z, bad, Z)
        with self.assertRaises(TypeError):
            estimate(Z, Z.astype(np.float32), Z)
        with self.assertRaises(ValueError):
            estimate(Z, Z+.1, Z)
        with self.assertRaises(ValueError):
            estimate(Z, Z, Z, family="other")
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
