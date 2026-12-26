"""Local checks independent of any real imagery. Run with python -B test_motion.py."""
from fractions import Fraction as F
import json
import math
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import demo
from demo import pm
from psf_motion_cone import _kernel as k


def exact_pair(e=F(1, 1000)):
    y = [F(1, 2) + F([0, 1, 0, -1][i % 4], 5) + e*(-1)**i for i in range(9)]
    z = [F(1, 2) + F([3, 4, -3, -4][i % 4], 25) - e*(-1)**i for i in range(9)]
    b = [0] + [(a-c)/2 for a, c in zip(y[2:], y[:-2])] + [0]
    return y, z, b


class Motion(TestCase):
    def test_kernel_vs_independent_box_integration(self):
        q, w = np.polynomial.legendre.leggauss(24)
        r = np.arange(-10*k.Q, 10*k.Q+1)
        u = (r[:, None]/k.Q + .5*q) / .75
        g = demo.phi(u) / .75
        for p, field in enumerate((g, -u*g/.75, (u*u-1)*g/.75**2)):
            ref = (field * (.5*w)).sum(axis=1)
            self.assertLessEqual(np.max(abs(k._samples(r, p)/k.S - ref)), 2/k.S)

    def test_independent_absolute_integrals(self):
        # Check support residuals against dense integration, including mixed signs.
        bank, _ = pm._prepared(9)
        b = bank[[0, 4, 16, 27, -5]]
        q, w = np.polynomial.legendre.leggauss(6)
        u = (np.arange(-9*k.Q, 18*k.Q)[:, None] + .5 + q*.5).ravel()/k.Q
        weights = np.tile(w/(2*k.Q), 27*k.Q)
        base = np.arange(9)[:, None] - u
        def response(t, p):
            r, l = (base+t+.5)/.75, (base+t-.5)/.75
            if p:
                return (demo.phi(r)-demo.phi(l))/.75
            return demo.cdf(r) - demo.cdf(l)
        y = response(0, 0)
        for order in (0, 1):
            a, rho, *_ = k.witness(b, order)
            for i in (0, 11, 16, 17, 32):
                v = response(i/k.Q-.5, order)
                residual = np.einsum("bi,ij->bj", b, v)-np.einsum("bi,ij->bj", a[i], y)
                integral = (np.abs(residual)*weights).sum(axis=1)/2
                self.assertTrue((integral <= rho[i]/k.E + 1e-10).all())

    def test_integer_range_and_budget(self):
        self.assertEqual(4*k.Q*k.S, 16*k.E)
        self.assertLess((32*k.Q+1)*10*k.P*k.S + 15, 2**63)
        self.assertLess((32*k.Q+1)*10*k.P*k.S//16 + 5*k.P*(4096+2*k.E), 2**63)
        self.assertLess(F(32, 2)*(F(12, 384*k.Q**4)+F(4, k.S))+F(1, 10**15),
                        F(4096, k.E))
        with self.assertRaises(ValueError):
            k.witness(np.array([[k.P, 1]], dtype=np.int64), 1)

    def test_exact_pair_and_band_scaling(self):
        d = 2/math.pi*math.atan(.75)
        for eps in (F(0), F(1, 1000)):
            y, z, b = exact_pair(eps)
            u, v = pm.slope(y, eps, b)
            self.assertGreater(u, F(1, 8))
            self.assertLess(v, F(22, 100))
            self.assertEqual(pm.slope(y, eps, [-3*i for i in b]), (-3*v, -3*u))
            l, h = pm.interval(y, z, eps)
            self.assertLess(h-l, .04)
            for lo, hi in ((l, h), pm.integrated(y, z, eps, b), pm.project(y, z, eps, b)):
                self.assertTrue(0 < lo <= d <= hi)
            self.assertEqual(pm.interval(z, y, eps), (-h, -l))
            self.assertEqual(pm.limit_step(.6, (l, h)), l)
            self.assertEqual(pm.limit_step(-.6, (l, h)), 0)
            self.assertEqual(pm.limit_step(-.6, (-h, -l)), -l)

    def test_off_grid_and_adversarial_error(self):
        for m in (4, 8):
            i = np.arange(-m, m+1, dtype=float)
            for name in demo.NAMES:
                y, _ = demo.scene(name, i)
                for d in (-.5, -.4999999999, -.3499181, -1e-8, 0., 1/66, .411111, .5):
                    z, _ = demo.scene(name, i+d)
                    dy = .003*np.sign(z-y)
                    a, b = y+dy, z-dy
                    l, h = pm.interval(a, b, .003+demo.GUARD)
                    self.assertTrue(l <= d <= h, (m, name, d, l, h))
                    self.assertEqual((-h, -l), pm.interval(b, a, .003+demo.GUARD))

    def test_unrestricted_signed_b(self):
        i = np.arange(-8, 9)
        b = np.cos(i*2.71) - .27*np.sin(1.1*i)
        for name in ("mixture", "edge", "spikes", "alias"):
            y, _ = demo.scene(name, i)
            lower, upper = pm.slope(y, demo.GUARD, b)
            for j, (l, h, lo, hi) in enumerate(pm.bands(y, demo.GUARD, b)):
                t = float((5*l+8*h)/13)
                ref = float(demo.scene(name, i+t)[1] @ b)
                self.assertTrue(lower <= lo <= ref <= hi <= upper, (name, j))
            z = demo.scene(name, i-.421)[0]
            for method in (pm.integrated, pm.project):
                lo, hi = method(y, z, demo.GUARD, b)
                self.assertTrue(lo <= -.421 <= hi)

    def test_alias_and_same_scene_ambiguity(self):
        i = np.arange(-4, 5)
        for d in (.375, .5):
            y = demo.scene("ambiguous", i, d)[0]
            z = demo.scene("ambiguous", i+d, d)[0]
            zz = demo.scene("ambiguous", i-d, d)[0]
            self.assertLess(np.max(abs(z-zz)), 3e-16)
            self.assertGreater(np.ptp(y), .03)
            self.assertLess(demo.gn(y, z, demo.central(y)), -1)
            lo, hi = pm.interval(y, z, demo.GUARD)
            self.assertTrue(lo <= -d and hi >= d)

    def test_quadratic_tangent_and_two_roots(self):
        def solve(a, b, c):
            return pm._cell(np.array([a]), np.array([b]), np.array([c]))
        self.assertEqual(solve(1, 1, 4), (pm._ONE//2, pm._ONE//2))
        self.assertIsNone(solve(2, 2, 4))
        for c in (3, 17, 102, 2**51):
            for a, b in ((0, c), (-3, 7), (1, 2), (c, 0), (4, -1)):
                ans = solve(a, b, c)
                for j in range(101):
                    if 100*((100-j)*a+j*b) <= c*j*(100-j):
                        self.assertTrue(ans and 100*ans[0] <= pm._ONE*j <= 100*ans[1])

    def test_rogue_fit_does_not_make_false_claims(self):
        y, z, b = exact_pair()
        fit, base = k._fit(9, 0)
        bad = np.full_like(fit, -.25)
        with patch.object(k, "_fit", return_value=(bad, base)):
            lo, hi = pm.project(y, z, F(1, 1000), b)
            self.assertTrue(lo <= .40966553 <= hi)
            dl, dh = pm.slope(y, F(1, 1000), b)
            self.assertTrue(dl < .1885 < dh)

    def test_flat_zero_and_fallback(self):
        f = [.5]*9
        full = (-.5, .5)
        self.assertEqual(pm.interval(f, f, 0), full)
        self.assertEqual(pm.interval(f, f, float("nan")), full)
        self.assertEqual(pm.interval(f, f, -.01), full)
        self.assertEqual(pm.interval([1]*9, [0]*9, 0), full)
        self.assertEqual(pm.interval([.5]*19, [.5]*19, 0), full)
        self.assertEqual(pm.slope(f, 0, [0]*9), (0, 0))
        self.assertEqual(pm.integrated(f, f, 0, [0]*9), full)
        self.assertEqual(pm.limit_step(.2, full), 0)

    def test_archived_results(self):
        data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf8"))
        for row in data["methods"].values():
            self.assertEqual((row["n"], row["included"], row["wrong"]), (720, 720, 0))
        self.assertEqual(data["counts"]["bad_step"] + data["counts"]["bad_band"], 0)
        for key in ("integrated", "project", "interval"):
            np.testing.assert_allclose(data["example"][key], demo.example()[key], atol=1e-9, rtol=0)


if __name__ == "__main__":
    main(verbosity=2)
