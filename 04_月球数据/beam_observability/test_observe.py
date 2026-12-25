"""Analytic, independently integrated and synthetic checks. No science data needed."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from counterexample import null_demo
from geometry import Layout
from transfer import (Design, TAU, angular_bands, bounded_drift, disk, disk_bands,
                      free_phases, phase, project, waves, wavevectors)


def artificial():
    rng = np.random.default_rng(834119)
    a = rng.uniform(-11., 11., size=(8, 2))
    b = a+rng.uniform(-25., 25., size=a.shape)
    return Layout(a, b, np.array([[3,4], [1,3], [3,4], [1,4]]*2), np.arange(1., 9.),
                  np.repeat(["X", "Y"], 4), np.repeat(["U", "V"], 4),
                  np.arange(8).astype(str), np.arange(16).reshape(8, 2).astype(str))


class Observable(unittest.TestCase):
    def test_polar_real_integral_unequal_discs(self):
        g = artificial()
        k = wavevectors([2., 3.712, 4., 17.], [18., 0., 117.1, 81.3])
        sizes = np.random.default_rng(834119).uniform(4., 8., size=(8, 2))
        u, w = np.polynomial.legendre.leggauss(48)
        rho = (u+1.)/2.
        a = np.arange(192)*(2.*np.pi/192.)
        points = rho[:, None, None]*np.column_stack((np.cos(a), np.sin(a)))
        def integrate(pos, d):
            p = pos[:, None, None, :]+points*(d[:, None, None, None]/2.)
            return np.einsum("erak,r->ek", np.exp(1j*(p@k.T)), rho*w)/len(a)
        reference = integrate(g.b, sizes[:, 1])-integrate(g.a, sizes[:, 0])
        assert_allclose(waves(g, k, sizes), reference, rtol=0., atol=1.e-8)

    def test_baseline_null_and_irregularity(self):
        g = artificial()
        g.b[:] = g.a+[0., 30.]
        k = wavevectors([6., 8., 60.], [0., 90., 0.])
        response = abs(waves(g, k))
        assert_allclose(response[:, :2], 0., atol=1.e-12)
        assert_allclose(response[:, 2], 2., atol=1.e-12)
        # Common shifts cannot undo the null. Unequal footprints can.
        sizes = np.tile([4., 6.], (len(g.a), 1))
        self.assertGreater(abs(waves(g, k, sizes)[:, 0]).min(), .1)
        g.b[0, 1] += .37
        self.assertGreater(abs(waves(g, k)[0, 0]), .3)

    def test_weighted_channel_and_frame_elimination(self):
        g = artificial()
        d = Design(g)
        k = wavevectors(27., np.array([0., 13., 89., 120.]))
        raw = waves(g, k).real
        bias = np.array([2.7, -1.1, .24])
        frame = np.arange(len(g.a))[:, None]/3.
        a = np.cos(g.a@k.T)+frame
        b = np.cos(g.b@k.T)+frame
        combined = d.sw*(b-a+(g.incidence()@bias)[:, None])
        direct = combined-d.c@np.linalg.lstsq(d.c, combined, rcond=None)[0]
        assert_allclose(project(d.sw*raw, d.q), direct, atol=1.e-10)
        assert_allclose(d.q.T@direct, 0., atol=1.e-10)
        self.assertEqual(d.q.shape[1], 2)

    def test_worst_phase_and_shared_translation(self):
        g = artificial()
        d = Design(g)
        k = wavevectors([4., 13., 42.1], [74.2, 110., 40.])
        z = project(d.sw*waves(g, k, 6.), d.q)
        lo, hi, _, phi = phase(z)
        shift = [3.1, -.71]
        moved = project(d.sw*waves(g, k, 6.)*np.exp(1j*(k@shift)), d.q)
        assert_allclose(phase(moved)[:2], (lo, hi), atol=1.e-12)
        for i in range(len(k)):
            sv = np.linalg.svd(np.column_stack([z[:, i].real, -z[:, i].imag]), compute_uv=False)
            assert_allclose(sv, [hi[i], lo[i]], atol=1.e-11)
            angles = np.r_[np.linspace(0., np.pi, 8193), phi[i], phi[i]+np.pi/2.]
            vals = np.linalg.norm((z[:, i, None]*np.exp(1j*angles)).real, axis=0)
            assert_allclose([vals.min(), vals.max()], [lo[i], hi[i]], atol=1.e-10)

    def test_two_edges_one_channel_pair(self):
        g = artificial().take([0, 2])
        out = Design(g).gains(wavevectors(8., np.arange(180.)), 6.)
        self.assertLess(out["lo"].max(), 1.e-10)
        self.assertGreater(out["hi"].max(), .1)

    def test_drift_independent_reference(self):
        # Two tracks. After removing a common phase, only their relative
        # phase varies. A dense reference has a Lipschitz discretization bound.
        g = artificial()
        d = Design(g)
        parts = d.groups(g.tracks)
        for wl in [4., 12.7, 61.3]:
            k = wavevectors(wl, 38.)
            z = d.sw*waves(g, k, 6.)
            nominal = phase(project(z, d.q))[0]
            for endpoint, (lower, upper) in [
                    (0., bounded_drift(d, k, 6., 0.)),
                    (min(np.pi, 8.*np.pi/wl), bounded_drift(d, k, 6., 2.)),
                    (np.pi, free_phases(d, z, parts))]:
                rel = np.linspace(-endpoint, endpoint, 16385)
                zz = np.tile(z, (1, len(rel)))
                zz[4:] *= np.exp(1j*rel)
                u = project(zz, d.q)
                # Min eigenvalue of the independently formed two-column Gram matrix.
                a = (u.real**2).sum(axis=0)
                b = (u.imag**2).sum(axis=0)
                c = (u.real*u.imag).sum(axis=0)
                sampled = np.sqrt(np.maximum(0., .5*(a+b-np.hypot(a-b, 2*c)))).min()
                margin = np.linalg.norm(z[4:])*endpoint/(len(rel)-1)
                self.assertLessEqual(lower[0], sampled+1.e-8)
                self.assertGreaterEqual(upper[0], sampled-margin-1.e-8)
                self.assertLessEqual(upper[0], nominal[0]+1.e-8)
                self.assertLessEqual(lower[0], upper[0]+1.e-8)
                if endpoint == 0.:
                    assert_allclose([lower[0], upper[0]], nominal[0], atol=1.e-10)

    def test_continuous_wavelength_bands(self):
        grid = np.linspace(2., 128., 24001)
        for diameter in [4., 6., 8.]:
            ranges, zeros = disk_bands(diameter)
            assert_allclose(disk(zeros, diameter), 0., atol=1.e-10)
            inside = np.any([(grid >= a)&(grid <= b) for a,b in ranges], axis=0)
            self.assertTrue(np.array_equal(inside, 2.*abs(disk(grid, diameter)) <= TAU))

    def test_angular_certificate(self):
        g = artificial()
        g.b[:] = g.a+[0., 23.5]
        intervals, undecided = angular_bands(g, 8., 6.)
        self.assertTrue(intervals and undecided)
        for a, b in intervals:
            k = wavevectors(8., np.linspace(a, b, 501))
            self.assertLessEqual(Design(g).gains(k, 6.)["cap"].max(), TAU+1.e-10)
        self.assertTrue(any(a <= 90. <= b for a,b in intervals))

    def test_synthetic_null_example(self):
        result = null_demo(artificial())
        self.assertLess(result["max_exact_difference_m"], 1.e-8)
        self.assertLess(result["max_p1_difference_m"], 1.e-8)
        self.assertGreater(result["sampled_ptp_m"], 1.)

    def test_limits(self):
        self.assertRaises(ValueError, wavevectors, 0., 45.)
        self.assertRaises(ValueError, disk, [4., 8.], -1.)
        assert_allclose(disk(11., 0.), 1.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
