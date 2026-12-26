"""Independent quadrature checks and certificate falsification on manufactured inputs."""
from copy import deepcopy
from fractions import Fraction as F
import json
from math import comb
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import ndtr

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psf_witness import certify, bracket, intervals, verify
from psf_witness.correction import V, bounds
from psf_witness.proof import D, X, U, Q, S, inputs, weights, merge, check_piece, primitive

HERE = Path(__file__).resolve().parent


def moments(m, density, d):
    """Direct 12-point Gauss-Legendre per spatial cell. No H or derivative stencil."""
    nodes, w = np.polynomial.legendre.leggauss(12)
    center = np.arange(-m, m+1, dtype=float)
    sites = np.r_[center, center+d]
    r = (m+4)*density
    u = (np.arange(-r, r)[:, None]+.5+.5*nodes)/density
    t = np.abs(sites[:, None, None]-u)
    k = ndtr((.5-t)/.75)-ndtr((-.5-t)/.75)
    return (k@w)/(2*density)


def evaluate(m, y, z, piece, t):
    """Reconstruct the candidate, including real-valued correction if present."""
    p = len(piece["controls"])-1
    coeff = np.array([comb(p, j)*t**j*(1-t)**(p-j) for j in range(p+1)])
    base = coeff@np.asarray(piece["controls"], float)/(2*U)
    d = ((1-t)*piece["left"]+t*piece["right"])/D
    M = moments(m, piece["density"], d)
    obs = np.r_[y, z]-.5
    if "right_inverse" in piece:
        R = np.asarray(piece["right_inverse"], float).T/V
        base = base+R@np.linalg.solve(M@R, obs-M@base)
    return float(np.max(abs(M@base-obs))), float(np.max(abs(base)))


class Witness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = json.loads((HERE/"baseline.json").read_text(encoding="utf8"))
        cls.zero = json.loads((HERE/"zero.json").read_text(encoding="utf8"))

    def test_bernstein_algebra(self):
        for p in range(5):
            for t in (F(0), F(2, 7), F(1, 2), F(1)):
                for i in range(p+1):
                    for k in range(Q+1):
                        expected = comb(p, i)*t**i*(1-t)**(p-i)*(2*t-1)**k
                        got = sum(v*t**j*(1-t)**(p+Q-j)
                                  for j, row in enumerate(weights(p)) for a, b, v in row
                                  if (a, b) == (i, k))
                        self.assertEqual(got, expected)

    def test_independent_cell_integration(self):
        for c in self.main+self.zero:
            for piece in c["proof"]["pieces"]:
                for t in (0., .122017, .5, .81, 1.):
                    err, maxabs = evaluate(c["m"], c["y"], c["z"], piece, t)
                    self.assertLessEqual(maxabs, .5+1.e-14)
                    self.assertLessEqual(err, c["eps"]+2.e-14)

    def test_gaussian_tails_and_derivatives(self):
        for tick in (-9*X, -8*X, -8*X+1, -X//3, 0, X, 8*X-1, 8*X, 9*X):
            t = tick/X
            h, cdf, g, gp, gpp = (v/S for v in primitive(tick))
            density = np.exp(-.5*(t/.75)**2)/(.75*np.sqrt(2*np.pi))
            np.testing.assert_allclose([h, cdf, g, gp, gpp],
                [t*ndtr(t/.75)+.75**2*density, ndtr(t/.75), density,
                 -t/.75**2*density, ((t/.75**2)**2-1/.75**2)*density],
                atol=2.e-15, rtol=0.)

    def test_registered_and_zero(self):
        self.assertEqual((len(self.main), len(self.zero)), (12, 6))
        for c in self.main+self.zero:
            q = bracket(c["y"], c["z"], c["eps"], c["proof"])
            self.assertEqual(json.loads(json.dumps(q)), c["bounds"])
            self.assertEqual(sum((h-l for l, h in q["unresolved"]), 0.), q["gap"])
            self.assertLessEqual(c["proof"]["lp_calls"], 64)
            if c["name"] == "binary" and c["eps"] < 2.**-10:
                self.assertEqual(q["inner"], [])
            else:
                self.assertGreater(q["inside"], 0.)
                self.assertTrue(any(l <= c["injected"] <= h for l, h in q["inner"]))

    def test_zero_correction(self):
        for c in self.zero:
            a, b, e = inputs(c["y"], c["z"], 0)
            for piece in c["proof"]["pieces"]:
                original = {k: v for k, v in piece.items() if k != "right_inverse"}
                residual = check_piece(a, b, F(1), original)[2]
                with self.assertRaises(ValueError):
                    check_piece(a, b, e, original)
                info = bounds(c["m"], piece, residual)
                self.assertLess(info["contraction"], 1)
                self.assertLess(info["required"], info["available"])
                bad = deepcopy(piece)
                for r in bad["right_inverse"]:
                    r[:] = [0]*len(r)
                with self.assertRaises(ValueError):
                    check_piece(a, b, e, bad)

    def test_falsify(self):
        c = self.main[1]
        for mode in ("extent", "control", "bright", "out", "missing", "sign", "lower"):
            cert = deepcopy(c["proof"])
            segment = cert["pieces"][0]
            y, z, eps = c["y"], c["z"], c["eps"]
            if mode == "extent":
                segment.update(left=-D//2, right=D//2)
                cert["intervals"] = [[-.5, .5]]
            elif mode == "control":
                segment["controls"][0][0] = U+1
            elif mode == "bright":
                for row in segment["controls"]:
                    row[:] = [U]*len(row)
            elif mode == "out":
                cert["intervals"][0][0] -= 1/D
            elif mode == "missing":
                segment["controls"][0].pop()
            elif mode == "sign":
                y, z = z, y
            else:
                eps = 0
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                verify(y, z, eps, cert)

    def test_global_constant_and_conflict(self):
        self.assertEqual(intervals([.375]*3, [.375]*3, 0.), [(-.5, .5)])
        self.assertEqual(intervals([.25], [.75], .25), [(-.5, .5)])
        p = certify([0.], [1.], 0.)
        self.assertEqual(bracket([0.], [1.], 0., p)["outer"], None)
        self.assertEqual(verify([0.], [1.], 0., p), [])
        self.assertEqual(merge([(10, 20), (-10, 0), (0, 2), (11, 12)]),
                         [[-10/D, 2/D], [10/D, 20/D]])

    def test_bad_inputs(self):
        for a, b, e in (([1.], [1.], -.1), ([0., 1.], [0., 1.], 0.),
                        ([np.nan], [1.], 1.), ([True], [0.], 0.)):
            with self.assertRaises(ValueError):
                certify(a, b, e)


if __name__ == "__main__":
    unittest.main(verbosity=2)
