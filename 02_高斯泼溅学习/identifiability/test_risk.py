"""Numerical checks independent of the repository's oracle."""
import csv
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from risk import frame_bounds, frame_columns, gain_distance, nuisance, pooled, selective, tail


class SimplePair(unittest.TestCase):
    def test_nadir_limits(self):
        for c in (1., .8, .5, 1.e-6):
            t, r = selective(0, c)
            self.assertAlmostEqual(r, .5)
            self.assertAlmostEqual(2*tail(t), c)
        self.assertAlmostEqual(selective(1e-9)[1], .5, places=8)
        self.assertLess(selective(30)[1], 1e-49)
        self.assertLess(selective(1.2, 1e-8)[1], .001)
        self.assertAlmostEqual(selective(1.2, .999999999)[1], tail(.6), places=8)
        for args in [(1, 0), (1, 1.1), (-1, .8), (math.inf, 1)]:
            with self.assertRaises(ValueError):
                selective(*args)

    def test_integrated_posterior_loss(self):
        # Direct integration over the real observation, no Gaussian CDF here.
        def pdf(x, m):
            return math.exp(-.5*(x-m)**2)/math.sqrt(2*math.pi)
        for d in (.1, 1., 3., 6.):
            for c in (.25, .8, 1.):
                t, risk = selective(d, c)
                mass = loss = 0.
                for a, b in ((-np.inf, -t), (t, np.inf)):
                    mass += quad(lambda x: .5*(pdf(x, d/2)+pdf(x, -d/2)), a, b)[0]
                    loss += quad(lambda x: .5*min(pdf(x, d/2), pdf(x, -d/2)), a, b)[0]
                self.assertAlmostEqual(mass, c, places=9)
                self.assertAlmostEqual(loss/mass, risk, places=9)

    def test_pooled_coverage(self):
        self.assertEqual(pooled([0, 0], [1, 3], .5), .5)
        self.assertAlmostEqual(pooled([0, 0], [1, 3], .75), 2.5/3)
        self.assertAlmostEqual(pooled([2, 2], [1, 1], .8), selective(2, .8)[1])
        self.assertLess(pooled([.2, 4], [1, 1], .5), .04)
        self.assertAlmostEqual(pooled([.2, 4], [1, 2], 1.), (tail(.1)+2*tail(2))/2)
        with self.assertRaises(ValueError):
            pooled([0, 1], [1, 1], .5)

    def test_absolute_risk(self):
        # Endpoints minimize posterior absolute loss, including the tie.
        y = np.linspace(-2, 6, 801)
        for p in (0., .1, .5, .9, 1.):
            loss = p*abs(y-3.) + (1-p)*abs(y+1.)
            self.assertAlmostEqual(loss.min(), 4*min(p, 1-p))

    def test_classwise_coverage(self):
        t, risk = selective(2, .8)
        for a in (1, 1.2, 1.7, 2., 3.):
            mass = tail(t-a)+tail(t+a)
            self.assertGreaterEqual(mass, .8-1e-13)
            self.assertLessEqual(tail(t+a)/mass, risk+1e-13)


class Nuisance(unittest.TestCase):
    def test_offset_and_gain_intersections(self):
        x = np.arange(15.).reshape(3, 5)
        d = nuisance(x[None], (x+4)[None], 1.)
        self.assertLess(d[0], 1e-12)
        self.assertLess(d[5], 1e-12)
        self.assertLess(gain_distance(x.ravel(), 1.1*x.ravel()), 1e-12)
        self.assertAlmostEqual(gain_distance(np.zeros(1), np.ones(1)), .9)

    def test_zero_shift_unit_gain(self):
        rng = np.random.default_rng(41)
        a, b = rng.normal(size=(2, 4, 8))
        for center in (True, False):
            p, m = (frame_columns(x, center) for x in (a, b))
            w, g = frame_bounds(p, m, (1., 1.), 0.)
            self.assertAlmostEqual(g, np.linalg.norm(p[:, 0]-m[:, 0]), places=10)
            self.assertAlmostEqual(w, g, places=10)

    def test_shift_intersection(self):
        p = frame_columns(np.array([[0., 1., 0.]]), False)
        m = frame_columns(np.array([[.2, .8, 0.]]), False)
        w, g = frame_bounds(p, m, (1., 1.))
        self.assertLess(w, 1e-7)
        self.assertLess(g, 1e-10)

    def test_geometry_bracket_and_feasible_samples(self):
        rng = np.random.default_rng(53)
        a, b = rng.normal(size=(2, 6, 8))
        p, m = (frame_columns(x, True) for x in (a, b))
        witness, gap = frame_bounds(p, m)
        self.assertLessEqual(gap, witness)
        self.assertLessEqual(witness, gain_distance(p[:, 0], m[:, 0]) + 1e-8)
        def random_member(A):
            g = rng.uniform(.9, 1.1)
            return g*(A[:, 0] + rng.uniform(0, .2)*A[:, rng.integers(1, 3)])
        for _ in range(100):
            self.assertLessEqual(gap, np.linalg.norm(random_member(p)-random_member(m))+1e-10)

    def test_nonconvex_counterexample(self):
        # The equal mixture of two shifted means need not itself be a shifted mean.
        p = frame_columns(np.array([[0., 1., 0.]]), False)
        target = np.array([.1, .8, .1])
        np.testing.assert_allclose(p[:, 0] + .1*(p[:, 1]+p[:, 2]), target)
        for i in (1, 2):
            t = (target-p[:, 0]) @ p[:, i] / (p[:, i] @ p[:, i])
            self.assertAlmostEqual(t, .15)
            self.assertGreater(np.linalg.norm(p[:, 0]+t*p[:, i]-target), .12)
        self.assertLess(2*tail(2), .05)


class Artifacts(unittest.TestCase):
    def test_group_constraints(self):
        with Path(__file__).with_name("groups.csv").open(encoding="utf-8") as f:
            groups = list(csv.DictReader(f))
        self.assertEqual(len(groups), 24)
        for row in groups:
            for suffix in ("p", "m"):
                self.assertLessEqual(float(row["pooled80_"+suffix]), float(row["c80_"+suffix])+1.e-10)

    def test_nesting_and_units(self):
        with Path(__file__).with_name("pairs.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 192)
        for row in rows:
            r = {k: float(v) for k, v in row.items()}
            for sequence in (("c50_p", "c80_p", "known_p", "offset_p", "affine_p"),
                             ("known_p", "gain_p", "affine_p", "joint_lb_p", "joint_ub_p"),
                             ("known_p", "shift_lb_p", "joint_lb_p"),
                             ("c80_p", "joint_c80_lb_p", "joint_c80_ub_p")):
                for k, l in zip(sequence, sequence[1:]):
                    self.assertLessEqual(r[k], r[l]+1.e-8)
            for key in ("known", "c80", "joint_lb", "joint_ub", "joint_c80_lb", "joint_c80_ub"):
                self.assertTrue(math.isclose(r[key+"_m"], r[key+"_p"]*r["depth_m"],
                                             rel_tol=3e-8))
            if r["half_angle_deg"] == 0:
                self.assertEqual(r["known_p"], .5)


if __name__ == "__main__":
    unittest.main()
