"""Regression and hand-solvable test cases, Python 3.12, NumPy only."""
import unittest
from math import sqrt

import numpy as np

from ellipsoid import Reject, fit, initialize, project
from synthetic import B, F, I, K, LEFT, RIGHT, image_cov, rel, scales


class Inversion(unittest.TestCase):
    def setUp(self):
        self.j = I[[[0, 1], [0, 2], [1, 2]]]
        self.s = np.array([[4., 2., -4.], [2., 5., -2.], [-4., -2., 13.]])
        self.f = image_cov(self.j, self.s)
        self.pair = fit(self.j[:2], self.f[:2], psf=0.)

    def test_exact_family(self):
        rec = self.pair
        self.assertLess(rel(rec.covariance, self.s), 1e-14)
        self.assertEqual(rec.rank, 5)
        self.assertAlmostEqual(np.linalg.norm(rec.delta), 6*sqrt(2))
        self.assertAlmostEqual(min(s[1, 2] for s in rec.endpoints()), -8.)
        self.assertAlmostEqual(max(s[1, 2] for s in rec.endpoints()), 4.)
        for e in rec.endpoints():
            self.assertEqual(np.linalg.matrix_rank(e, tol=1e-11), 2)
        for t in (-.9, -.1, 0., .25, .8):
            s = rec.at(t)
            self.assertAlmostEqual(np.linalg.det(s), 144*(1-t*t))
            self.assertLess(rel(image_cov(self.j[:2], s), self.f[:2]), 1e-14)
        self.assertRaises(Reject, rec.at, 1.)
        self.assertRaises(Reject, rec.at, -1.)
        np.testing.assert_allclose(rec.sigma_bounds([1, 0, 0]), [2., 2.])
        np.testing.assert_allclose(rec.sigma_bounds([0, 1, 1]), [1., sqrt(13)])
        self.assertAlmostEqual(rec.match_prior(rec.at(-.8), rho_limit=.5), -.5)

    def test_singular_and_indefinite(self):
        for x in (-8., 4., 5.):
            s = self.s.copy()
            s[1, 2] = s[2, 1] = x
            screens = image_cov(self.j, s)
            self.assertGreater(np.min(np.linalg.eigvalsh(screens)), 0)
            self.assertRaises(Reject, fit, self.j, screens, psf=0.)
            self.assertRaises(Reject, self.pair.extra_view, self.j[2], screens[2],
                              psf=0., budget_px2=0.)

    def test_extra_view(self):
        target = image_cov(self.j[2], self.pair.at(.75))
        gate = self.pair.extra_view
        lo, hi, gain = gate(self.j[2], target, psf=0., budget_px2=0.)
        self.assertAlmostEqual(lo, .75)
        self.assertEqual(lo, hi)
        lo, hi, _ = gate(self.j[2], target+.2*np.eye(2), psf=0.,
                         budget_px2=sqrt(.08+(.3*gain)**2))
        self.assertAlmostEqual(lo, .45)
        self.assertEqual(hi, 1.)
        self.assertRaises(Reject, gate, self.j[2], target+.2*np.eye(2), psf=0., budget_px2=.1)
        self.assertRaises(Reject, gate, self.j[0], self.f[0], psf=0., budget_px2=1.)

    def test_incompatible(self):
        # R012: the orthogonal projection onto the linear image loses SPD.
        bad = np.array([np.eye(2), [[9., 2.9], [2.9, 1.]]])
        self.assertRaises(Reject, fit, self.j[:2], bad, psf=0., budget_px2=10.)
        f = self.f[:2].copy()
        f[1, 0, 0] += .02
        self.assertRaises(Reject, fit, self.j[:2], f, psf=0.)
        x = fit(self.j[:2], f, psf=0., budget_px2=.015)
        self.assertAlmostEqual(x.residual_px2, .02/sqrt(2))
        self.assertAlmostEqual(x.covariance[0, 0], 4.01)

    def test_repeated_and_near_parallel(self):
        self.assertRaises(Reject, fit, self.j[[1, 1]], self.f[[1, 1]], psf=0.)
        j = self.j[[0, 1, 0]]
        j[2] = np.array([[0., 2.], [-.5, .1]])@j[0]
        rec = fit(j, image_cov(j, self.s), psf=0.)
        self.assertEqual(rec.rank, 5)
        self.assertLess(rel(rec.covariance, self.s), 1e-12)
        j[2, 1, 2] += 1e-12
        self.assertRaises(Reject, fit, j, image_cov(j, self.s), psf=0.)

    def test_invariance(self):
        r, _ = np.linalg.qr(np.array([[1., 2., 6.], [2., 1., -5.], [3., -2., 1.]]))
        change = np.array([[[1., 1.], [0., .5]], [[2., 0.], [-1., 1.]]])
        j = change@self.j[:2]@r.T
        s = r@self.s@r.T
        rec = fit(j, image_cov(j, s), psf=0.)
        self.assertLess(rel(rec.covariance, s), 1e-13)
        self.assertLess(rel(rec.delta@rec.delta, r@self.pair.delta@self.pair.delta@r.T), 1e-13)

    def test_psf(self):
        self.assertRaises(Reject, fit, self.j, self.f, psf="shared")
        self.assertRaises(Reject, fit, self.j, self.f, psf=None)
        self.assertRaises(Reject, fit, self.j, self.f, psf=-1.)
        j = self.j.copy()
        j[0] *= 2
        f = image_cov(j, self.s)+.7*np.eye(2)
        rec = fit(j, f, psf="shared")
        self.assertLess(rel(rec.covariance, self.s), 1e-12)
        self.assertAlmostEqual(rec.psf_px2[0, 0, 0], .7)

    def test_t11_closed_form(self):
        for row in scales():
            z = row["Z_m"]
            h = B/(2*z)
            for m in (2, 3):
                # Eigenvalues of the (xx,zz) Gram block plus the other four.
                big = (m+2*h**4+sqrt((m-2*h**4)**2+16*h**4))/2
                low = 2*h*h if m == 2 else (2*m-4)*h**4/big
                key = "condition2_visible" if m == 2 else "condition3_mid"
                self.assertAlmostEqual(row[key]/sqrt(big/low), 1., places=10)
            self.assertAlmostEqual(row["ignored_psf_xx_mm2"], .3*(z/F)**2*1e6, places=8)

    def test_centre_rejection(self):
        c = np.array([LEFT, RIGHT])
        x, j = project([.1, .2, 4.], c, I, K)
        s = image_cov(j, self.s)
        x[0, 1] += .01
        self.assertRaises(Reject, initialize, x, s, c, I, K, psf=0.)
        self.assertRaises(Reject, initialize, x[[0, 0]], s, c, I, K, psf=0.)
        self.assertRaises(Reject, project, [0., 0., -1.], c, I, K)
        self.assertRaises(Reject, project, [.1, .1, 4.], c, -I, K)
        self.assertRaises(Reject, fit, self.j, self.f*np.nan, psf=0.)

    def test_documented_call(self):
        c = np.array([LEFT, RIGHT, [0., 0., 0.]])
        xy, j = project([0., 0., 5.], c, I, K)
        s = np.array([np.diag([x, 4.]) for x in (16., 16., 14.4)])
        seed = initialize(xy[:2], s[:2], c[:2], I, K, psf=0.)
        pair = seed.fit
        rho = pair.lateral_prior(j[0], s[0], psf=0., rho_limit=1-1e-6)
        seed.parameters(rho)
        left, right, gain = pair.extra_view(j[2], s[2], psf=0., budget_px2=.01)
        self.assertAlmostEqual(gain, 8.)
        self.assertAlmostEqual(abs(left+right)/2, .8)
        self.assertLess(rel(pair.at((left+right)/2), fit(j, s, psf=0.).covariance), 1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
