"""Additional analytic checks after inference freeze. No development or trial input."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shape_evidence import estimate
from shape_evidence.support import X, Y, T, U, J, B, diff
from audit import audit_action

Z = (2*X+Y-48)/64


class Boundaries(unittest.TestCase):
    def test_misspecified_prior(self):
        # This envelope contains both an unregistered small pit and all registered hills.
        a, b = Z-1/64, Z+144/64
        unregistered = Z-(((X-16)**2+(Y-16)**2 <= 4).astype(float)/64)
        for name in ("signed", "annulus", "box"):
            self.assertTrue((estimate(Z, a, b, family=name).height_m == Z).all())
        reduced = estimate(Z, a, b)
        self.assertEqual(reduced.signs, (1,))
        self.assertEqual(reduced.candidates, 132300)
        damage = abs(reduced.height_m-unregistered)-abs(Z-unregistered)
        self.assertTrue((damage >= 0).all())
        self.assertEqual(int((damage > 0).sum()), 195)
        self.assertEqual(int(damage.sum()*64), 4560)

    def test_endpoint_attainability(self):
        # Exact high/low witnesses with one anchored endpoint per edge and unclipped rows.
        z = (Z*T).astype(np.int64)
        low = z+(1+(X+Y) % 9)*U
        high = z+(96+(X+2*Y) % 31)*U
        for sign in (-1, 1):
            a, b = (low, high) if sign == 1 else (2*z-high, 2*z-low)
            result = estimate(Z, a/T, b/T, family="signed")
            audit_action(Z, result)
            s = result.support
            d = abs(X[:, None, :]-X[:, :, None])*B
            l = (a[:, None, :]-d).max(axis=-1)
            h = (b[:, None, :]+d).min(axis=-1)
            self.assertTrue((s.low == l-z).all() and (s.high == h-z).all())
            for i, col in enumerate(J):
                for expected, row in (
                    (s.dl[:, i], np.minimum(h, l[:, [col]]+B*abs(X-col))),
                    (s.dh[:, i], np.maximum(l, h[:, [col]]-B*abs(X-col)))):
                    self.assertTrue(((row >= a) & (row <= b)).all())
                    self.assertTrue((abs(np.diff(row, axis=1)) <= B).all())
                    self.assertTrue((diff(row-z)[:, i] == expected).all())


if __name__ == "__main__":
    unittest.main()
