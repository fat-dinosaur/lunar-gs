"""Deterministic artificial examples only. No custody or formal data."""
from fractions import Fraction as F
from math import cos, erf, exp, pi, sqrt
import os
from pathlib import Path
import sys
import unittest

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import psf_affine_cone as a
from psf_affine_cone._kernel import E, P, Q, witnesses


def step(x):
    # Integrated Gaussian CDF, analytically convolved with a unit box.
    def h(v):
        t = v/.75
        return v*.5*(1+erf(t/sqrt(2)))+.75*exp(-t*t/2)/sqrt(2*pi)
    return h(x+.5)-h(x-.5)


def artificial(n, d, g, b, eps):
    i = np.arange(n)-n//2
    def scene(t):
        return np.array([.02+.96*step(j+t+.15)-.58*step(j+t-2.8) for j in i])
    return (scene(0)+eps*(i % 3-1)*.875, g*scene(d)+b+eps*(i % 5-2)*.4375)


def genuine(cell, g, b):
    u = 1/F(g)
    k = (15*u-12)/8
    c = 15*E*((u-1)/2-u*F(b))
    l, h = a._closure(cell)
    if not l <= k*a.GRID <= h:
        return False
    for l0, l1, h0, h1 in cell.T.tolist():
        if not (1-k)*l0+k*l1 <= c <= (1-k)*h0+k*h1:
            return False
    return True


class Affine(unittest.TestCase):
    def test_flat_all_d(self):
        for n in (9, 17):
            for y, z in ((0., -.125), (.5, .5), (1., 1.375)):
                for eps in (2**-28, 2**-10):
                    noise = (np.arange(n) % 2*2-1)*eps
                    self.assertEqual(a.comparisons(y+noise, z-noise, eps), (a.FULL,)*3)

    def test_gain_alias(self):
        # A nonconstant input with identical pairs at d=0 and d=+/-1/8.
        g = 1/cos(pi/8)
        self.assertTrue(.75 <= g <= 1.25 and abs((1-g)/2) <= .125)
        amp = .4*exp(-.5*(.75*pi)**2)*2/pi
        y = .5+amp*(-1.)**np.arange(-8, 9)
        lo, hi = a.interval(y, y, 2**-28)
        self.assertTrue(lo <= -.125 and hi >= .125)

    def test_ramp_all_d(self):
        # clip(.5+x/40,0,1), with b=-d/40. The Gaussian tail fits in eps.
        y = .5+np.arange(-8, 9)/40
        self.assertEqual(a.interval(y, y, 2**-28), a.FULL)

    def test_continuum_and_reverse(self):
        count = directions = 0
        for n in (9, 17):
            for g, b in ((.75, -.125), (1.25, .125), (13/16, 5/64), (1., 0.)):
                for eps in (2**-28, 2**-10):
                    for d in (-.5, -.5+2**-29, -.1147, 0., 2**-24, .17613, .5):
                        y, z = artificial(n, d, g, b, eps)
                        before = y.copy(), z.copy()
                        loose, diff, h = a.comparisons(y, z, eps)
                        self.assertEqual(h, a.interval(y, z, eps))
                        self.assertTrue(loose[0] <= h[0] <= d <= h[1] <= loose[1])
                        self.assertTrue(diff[0] <= d <= diff[1])
                        rev = a.interval(y[::-1], z[::-1], eps)
                        self.assertTrue(rev[0] <= -d <= rev[1])
                        np.testing.assert_array_equal(y, before[0])
                        np.testing.assert_array_equal(z, before[1])
                        if abs(d) > .1:
                            count += 1
                            directions += h[0] > 0 or h[1] < 0
                        for proposal in (-.3, 0., .7):
                            s = a.limit_step(proposal, h)
                            self.assertTrue(s*d >= 0 and s*proposal >= 0 and
                                            abs(s) <= min(abs(proposal), abs(d)))
        self.assertEqual(directions, count)

    def test_true_calibration_survives_subdivision(self):
        for j in range(Q):
            k = (j*109+733) % a.SUB
            d = (j+k/a.SUB)/Q-.5
            g, b = (13/16, 5/64) if j % 2 else (1.25, .125)
            y, z = artificial(9 if j % 3 else 17, d, g, b, 2**-28)
            _, spec = a._setup(y, z, 2**-28)
            self.assertTrue(genuine(a._coarse(spec)[j], g, b))
            for side in (False, True):
                self.assertTrue(genuine(a._part(spec, j, k, side), g, b))

    def test_pairs_are_not_joint(self):
        # c <= 0. Individually lambda>=1/4 and lambda<=1/10 are possible.
        cell = np.array([[10, -4, -40], [-30, 36, -40], [40, 40, 0], [40, 40, 0]])
        cell = np.column_stack((cell, [-40, -40, 40, 40])).astype(np.int64)
        self.assertTrue(a._difference(cell))
        self.assertIsNone(a._closure(cell))

    def test_nondyadic_contact(self):
        cell = np.array([[1, -1, -8], [-2, 2, -8], [8, 8, 0], [8, 8, 0]], dtype=np.int64)
        left, right = a._closure(cell)
        self.assertLessEqual(3*left, a.GRID)
        self.assertGreaterEqual(3*right, a.GRID)

    def test_projection_arithmetic(self):
        for n in (9, 17):
            x = np.arange(n) % 2*2.-.5
            y, z, eps = a._read(x, x[::-1], .125)
            left, right, rho, ny, nz, mass, curve = witnesses(n)
            _, (bounds, _, pad) = a._setup(x, x[::-1], .125)
            self.assertTrue((mass >= P//4).all() and (rho <= 5*P*E).all())
            self.assertTrue((rho[Q//2] == 0).all())
            self.assertTrue((ny <= 4*P).all() and (nz <= 4*P).all())
            for k, u in enumerate((12, 20)):
                yc, zc = left.astype(object) @ y, right.astype(object) @ z
                c = 15*yc-u*zc
                r = 15*(rho.astype(object)+ny.astype(object)*eps)+u*nz.astype(object)*eps
                np.testing.assert_array_equal(bounds[:, k, :-1], (c-r)//mass)
                np.testing.assert_array_equal(bounds[:, k+2, :-1], -((-(c+r))//mass))
            self.assertTrue((pad[:, :-1]*np.minimum(mass[:-1], mass[1:]) >= 15*curve).all())

    def test_unsupported(self):
        for z, eps in (([float("nan")]*9, 0.), ([2]*9, 0.), ([0]*17, 0.), ([0]*9, -1)):
            self.assertEqual(a.interval([0]*9, z, eps), a.FULL)
        self.assertEqual(a.interval([0]*8, [0]*8, 0), a.FULL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
