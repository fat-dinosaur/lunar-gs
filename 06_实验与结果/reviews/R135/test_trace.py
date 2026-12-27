"""Deterministic formula and certificate tests using no experimental data."""
import json
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_check as t
import curvature as c
from readout import estimate, shape, parameters
np = t.np


class Checks(unittest.TestCase):
    def test_signs_direct_filter(self):
        a, b, lam = t.values()
        self.assertEqual(a["K"], F(1859, 3000))
        self.assertEqual(b["K"], F(30707469, 80668000))
        self.assertEqual(a["Q1_south"], a["Q1_east"])
        self.assertLess(b["Q1_east"], b["Q1_south"])
        for i in range(11):
            r = F(i, 10)
            noise = lambda key: a[key]+r*(b[key]-a[key])
            self.assertEqual(noise("W")+lam*noise("K"), a["T"])
        self.assertEqual(t.inertia()["positive"], 1885)
        self.assertEqual(t.inertia()["negative"], 2340)

    def test_certificate(self):
        z = json.loads(c.FILE.read_bytes())
        cert = c.certify(z)
        self.assertEqual(cert, z["certificate"])
        self.assertEqual(cert["marginal_negative"], 36)
        # Check the stored upper ratio, the sign of the endpoints and the
        # rational lower bound; no comparisons use float rounding here.
        get = lambda k: F(cert[k]["num"], cert[k]["den"])
        self.assertLess(get("bias_ratio_upper"), F(1000000000024, 10**12))
        self.assertLess(get("comparison_to_W"), F(17724, 1000))
        self.assertLess(F(3118525436, 10**10), get("s_minus_lower"))
        self.assertGreater(F(3118525437, 10**10), get("s_minus_upper"))
        z["columns"][0] = [0]*63
        with self.assertRaises(ValueError):
            c.certify(z)

    def test_inertia(self):
        a = np.array([[3, 2, 0], [2, 1, 0], [0, 0, -5]], dtype=object)
        self.assertEqual(c.inertia(a), 2)
        with self.assertRaises(ValueError):
            c.inertia(np.zeros((3, 3), dtype=object))

    def test_comparison(self):
        def inv(i):
            return F(1, min(i+1, 3, 63-i)) if 0 <= i < 63 else F(0)
        terms = [4*min(j+1, 5, 65-j)*(inv(j)+2*inv(j-1)+inv(j-2)) for j in range(65)]
        self.assertEqual(max(terms), 28)

    def test_readout(self):
        i, j = np.indices((65, 65))
        plane = 7+2*i-3*j
        impulse = ((i == 32) & (j == 32)).astype(float)
        self.assertAlmostEqual(shape(impulse), 22/(25*4225), places=15)
        self.assertLess(shape(plane), 1e-24)
        _, s, lam, noise, mid = parameters()
        self.assertAlmostEqual(estimate(plane), -mid)
        self.assertAlmostEqual(estimate(plane, 0), -noise)
        self.assertAlmostEqual(estimate(plane, s/2), -noise-lam*s/4)
        self.assertAlmostEqual(estimate(plane, s), -mid)
        stripe = (-1.)**j
        self.assertEqual(np.mean(np.diff(stripe, n=2, axis=1)**2), 16)
        for M in (None, 0, .1, 1):
            self.assertAlmostEqual(estimate(stripe, M), estimate(stripe+plane, M), places=12)
        for bad in (np.zeros((65, 64)), np.full((65, 65), np.nan), plane*1j):
            with self.assertRaises(ValueError):
                estimate(bad)
        for M in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                estimate(plane, M)


if __name__ == "__main__":
    unittest.main(verbosity=2)
