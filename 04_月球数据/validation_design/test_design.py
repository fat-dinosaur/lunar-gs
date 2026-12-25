"""Synthetic numerical checks. No access to measurement products."""
from itertools import combinations_with_replacement
from math import comb
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import jn_zeros

from layouts import BASE, PRIMARY, SWAP, PREMIUM, Offer, Template, Design, assemble, controls, directions
from bounds import (Probe, grid_modes, powers, certify, exchange, allocations, finite_scores,
                    update_upper, _evaluate, MIN_FREQ, MAX_FREQ)
from beam_observability import bounded_drift, waves


def artificial(name="A", step=29.):
    # Two outer pairs and a triangle in the center frame.
    mid = np.array([[0., -48.], [.6, 0.], [-.41, 46.7]])
    lower = mid-[0., step/2.]
    upper = mid+[0., step/2.]
    x = [21., 2.]
    ch = 1 if name == "A" else 2
    return Template(name, ch, np.vstack((lower, x, x)), np.vstack((upper, lower[1], upper[1])),
                    np.array([[3,4]]*3+[[ch,3], [ch,4]]), np.array([0,1,2,1,1]),
                    "synthetic", 1, step)


def independent_power(offer, q):
    """Direct constrained least squares per real component followed by a 2-column SVD."""
    g = offer.matrix()
    b = g.incidence()
    rootw = np.sqrt(g.w)[:, None]
    z = waves(g, 2.*np.pi*q, 8.)
    out = []
    for col in z.T:
        u = np.stack([col.real, -col.imag], axis=1)
        coeff = np.linalg.lstsq(rootw*b, rootw*u, rcond=None)[0]
        r = rootw*(u-b@coeff)
        out.append(np.linalg.svd(r, compute_uv=False)[-1]**2)
    return np.array(out)


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(836119)
        self.shape = {"A": artificial(), "B": artificial("B", 32.)}

    def test_budget_and_rigid_rotation(self):
        for kind, count in [(PRIMARY, 6), (SWAP, 6), (PREMIUM, 7)]:
            for seq in controls(self.shape, 4, kind).values():
                self.assertEqual(sum(p.returns for p in seq), 6+4*count)
                self.assertEqual(len(set(assemble(seq).frames)), 15)
                for p in seq:
                    self.assertLess(np.linalg.norm(np.vstack([p.a,p.b]), axis=1).max()+6., 96.)
                    assert_allclose(p.w.sum(), 1.)
                    for i in range(3):
                        assert_allclose(p.w[p.frame == i].sum(), 1./3.)
                    m = (p.spots[:, 0] == 3) & (p.spots[:, 1] == 4)
                    d = (p.b-p.a)[m]
                    angle = np.degrees(np.arctan2(*d.mean(axis=0))) % 360.
                    self.assertAlmostEqual(angle, p.angle_deg)
                    assert_allclose(np.linalg.norm(d, axis=1), self.shape[p.name].length)

    def test_parallel_and_orientation_counterexample(self):
        a = self.shape["A"].offer(0.)
        b = self.shape["A"].offer(90.)
        parallel, crossed = assemble([a]*8), assemble([a,b])
        self.assertAlmostEqual(directions(parallel)["effective_dimension"], 1.)
        self.assertAlmostEqual(directions(crossed)["effective_dimension"], 2.)
        # An east-west wave is invisible to north-south pairs. At wavelength
        # equal to the baseline it also vanishes on the perpendicular pair.
        q = np.array([[1./29., 0.]])
        self.assertLess(abs(waves(crossed, q*2*np.pi)).max(), 1.e-10)
        self.assertLess(abs(waves(parallel, q*2*np.pi)).max(), 1.e-10)
        q = grid_modes([20., 46.], 4.)
        assert_allclose(powers([Probe(a)]*8, q).mean(axis=1), powers([Probe(a)], q)[:, 0])

    def test_disk_zero_and_diameter_order(self):
        catalog = [Probe(t.offer(25.)) for t in self.shape.values()]
        wl = np.pi*6./jn_zeros(1, 1)[0]
        self.assertLess(powers(catalog, grid_modes([wl]), 6.).max(), 1.e-18)
        q = grid_modes()
        for d in [4., 5.57, 7.1, 8.]:
            self.assertTrue((powers(catalog, q, d)+1.e-10 >= powers(catalog, q, 8.)).all())

    def test_svd_and_channel_noise(self):
        q = grid_modes([13.13, 41.7], 10.)
        for kind in [PRIMARY, SWAP, PREMIUM]:
            p = self.shape["A"].offer(11., kind)
            assert_allclose(powers([Probe(p)], q)[:, 0], independent_power(p, q), atol=1.e-10)
            g = p.matrix()
            b = g.incidence()
            # A constant channel signal can be nonzero before projection.
            bias = b@np.arange(b.shape[1])
            self.assertGreater(np.linalg.norm(bias), .1)
            self.assertLess(np.linalg.norm(Probe(p).op@bias), 1.e-10)

    def test_swap_and_premium(self):
        q = grid_modes()
        offers = [self.shape["B"].offer(34., k) for k in [PRIMARY, SWAP, PREMIUM]]
        p = [Probe(o) for o in offers]
        self.assertEqual([a.rank for a in p], [2, 1, 2])
        val = powers(p, q)
        self.assertLess(val[:, 1].max(), 1.e-10)
        self.assertTrue((val[:, 2] <= val[:, 0]+1.e-10).all())
        # Profiling out the one-time channel leaves half the weight
        # on the main difference in the triangular frame, before re-centering.
        z = waves(offers[0].matrix(), 2*np.pi*q, 8.).real
        w = np.array([1., .5, 1.])/3.
        alt = z-np.average(z, axis=0, weights=w)
        lhs = np.sum(w[:, None]*alt**2, axis=0)
        rhs = np.sum((p[2].op@waves(offers[2].matrix(), 2*np.pi*q, 8.).real)**2, axis=0)
        assert_allclose(lhs, rhs, atol=1.e-10)

    def test_shift_and_two_pass_dense_phase(self):
        g = assemble([self.shape["A"].offer(15.), self.shape["B"].offer(82., PREMIUM)])
        d = Design(g)
        k = 2*np.pi*grid_modes([17.], 45.)[1:2]
        z = d.sw*waves(g, k, 8.)
        # A global translation is absorbed into the free common phase.
        ref = d.gains(k, 8.)["lo"][0]
        a = z*np.exp(1j*k.dot([1.63, -.27]))
        a -= d.q@(d.q.T@a)
        self.assertAlmostEqual(ref, np.linalg.svd(np.hstack((a.real,a.imag)), compute_uv=False)[-1])
        # Relative phase spans [-2*T*|k|, 2*T*|k|] for two passes.
        lo, hi = bounded_drift(d, k, 8., shift_m=2.)
        extent = 4.*np.linalg.norm(k)
        angles = np.linspace(-extent, extent, 16001)
        mat = np.tile(z, (1, len(angles)))
        mat[3:] *= np.exp(1j*angles)
        mat -= d.q@(d.q.T@mat)
        eig = .5*(np.sum(abs(mat)**2, axis=0)-abs(np.sum(mat**2, axis=0)))
        dense = np.sqrt(eig.min())
        self.assertLessEqual(lo[0], dense+1.e-8)
        self.assertGreaterEqual(hi[0], dense-extent*np.linalg.norm(z[3:])/16000.-1.e-8)

    def test_catalog_upper_against_full_enumeration(self):
        # Exercise repeated indices and the zero-, one- and two-addition cases.
        for budget in range(5):
            idx, counts = allocations(5, budget)
            self.assertEqual(len(idx), comb(4+budget, budget))
            assert_allclose(counts.sum(axis=1), budget+1.)
            new = self.rng.uniform(size=(387, 6))**2
            old = self.rng.uniform(size=(101, 6))**2
            score = update_upper(finite_scores(counts, old), idx, new)
            brute = [np.vstack((old, new))[:, [0,*choice]].mean(axis=1).min()
                     for choice in combinations_with_replacement(range(1,6), budget)]
            assert_allclose(score, brute, atol=1.e-12, rtol=0.)

    def test_interval_boxes_against_samples(self):
        plans = [Probe(p) for p in controls(self.shape, 3)["even"]]
        for half in (1.e-3, 1.e-4, 1.e-5):
            centers = self.rng.uniform(-.07, .07, (512, 2))
            centers[:, 0] = abs(centers[:, 0])
            c, lower, _, _, _ = _evaluate(plans, centers, half)
            q = c[:, None]+self.rng.uniform(-half, half, (len(c), 19, 2))
            freq = np.linalg.norm(q, axis=2)
            valid = (freq >= MIN_FREQ) & (freq <= MAX_FREQ)
            actual = np.sqrt(powers(plans, q[valid]).mean(axis=1))
            self.assertTrue((actual+1.e-8 >= np.broadcast_to(lower[:, None], valid.shape)[valid]).all())

    def test_continuous_certificate_and_small_catalog(self):
        root = self.shape["A"].offer(BASE)
        offers = [self.shape["B"].offer(a) for a in (5., 38., 94., 153.)]
        seq, cert, ub, _, count = exchange(root, offers, 2, rounds=3)
        self.assertEqual(count, 10)
        freq = np.linspace(MIN_FREQ, MAX_FREQ, 137)
        q = grid_modes(1./freq, .5)
        dense = np.sqrt(powers([Probe(x) for x in seq], q).mean(axis=1)).min()
        self.assertGreaterEqual(dense+1.e-8, cert.lower)
        self.assertLessEqual(cert.lower, ub+1.e-8)
        direct = np.sqrt(np.mean([independent_power(x, cert.witness[None])[0] for x in seq]))
        self.assertAlmostEqual(cert.upper, direct, places=9)
        for a,b in combinations_with_replacement(offers, 2):
            other = certify([Probe(root), Probe(a), Probe(b)])
            self.assertLessEqual(other.lower, ub+1.e-8)

    def test_no_budget_claim(self):
        p = [Probe(a) for a in controls(self.shape, 4)["even"]]
        c = certify(p, max_splits=0, tolerance=1.e-8)
        self.assertEqual(c.splits, 0)
        self.assertEqual(c.stop, "budget")
        self.assertLessEqual(c.lower, c.upper)


if __name__ == "__main__":
    unittest.main(verbosity=2)
