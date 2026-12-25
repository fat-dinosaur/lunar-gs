"""Artificial references and artificial charts only."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beam_group import Grid, BeamPlan
from beam_shift import ShiftTable, hierarchical_weights, frame_offsets


def table(values, *, radius=1., frame=None, track=None, **kw):
    e = len(values)
    return ShiftTable([-1., 1.], values, np.zeros(e), np.full(e, 1./e),
                      [0]*e if track is None else track, [0]*e if frame is None else frame,
                      radius_m=radius, **kw)


class TestShift(unittest.TestCase):
    def setUp(self):
        self.x, self.y = np.meshgrid([-1., 1.], [-1., 1.])

    def test_weights(self):
        w = hierarchical_weights([1, 1, 1, 1, 1, 2], [0, 0, 0, 0, 1, 0],
                                 [1, 1, 1, 2, 3, 1], [0, 0, 1, 0, 1, 0])
        assert_allclose(w, [1/32, 1/32, 1/16, 1/8, 1/4, 1/2])
        self.assertRaises(ValueError, hierarchical_weights, [0], [0], [], [1])

    def test_not_separate_method_extrema(self):
        x = self.x
        t = table(np.array([[3.+x, 2.+x, 2.-x]]))
        results = t.compare_all()
        assert_allclose(results[1]["outer_m"], [1., 1.], rtol=0., atol=1.e-8)
        assert_allclose(results[2]["outer_m"], [-1., 3.], rtol=0., atol=1.e-8)
        assert_allclose(results[2]["mae_m"][:, 0]-results[2]["mae_m"][:, 1], 1.)
        self.assertTrue(t.audit(results[1]))

    def test_levels_and_tracks(self):
        x = self.x
        p = np.stack([[3.+x, 3.+0.*x], [3.-x, 3.+0.*x],
                      [3.+x, 3.+0.*x], [3.-x, 3.+0.*x]])
        t = table(p, frame=[0, 0, 1, 2])
        for mode, span in [("track", 0.), ("frame", .5), ("edge", 1.)]:
            o = t.compare(mode=mode)
            assert_allclose(o["outer_m"], [-span, span], atol=1.e-8, rtol=0.)
            self.assertTrue(t.audit(o))
        self.assertRaises(ValueError, t.mae, o["shifts_es_m"][0], "track")
        two = table(p, track=[0, 1, 0, 1])
        assert_allclose(two.compare()["witness_m"], [-1., 1.])

    def test_circle_tangency_and_square(self):
        x, y = self.x, self.y
        p = np.array([[3.+.3*x+.4*y, 2.+0*x]])
        for radius, span in [(0., 0.), (.65, .325), (1., .5), (None, .7)]:
            t = table(p, radius=radius)
            o = t.compare()
            assert_allclose(o["witness_m"], [1.-span, 1.+span], atol=1.e-10, rtol=0.)
            self.assertTrue(t.audit(o))
        # A disk tangent to interior grid lines exercises cut-cell filtering.
        axis = np.arange(-2., 3.)
        x, y = np.meshgrid(axis, axis)
        t = ShiftTable(axis, np.array([[5.+x, 1.+0*y]]), [0.], [1.], [0], [0], radius_m=1.)
        assert_allclose(t.compare()["witness_m"], [3., 5.], atol=1.e-10)

    def test_kink_and_truncation(self):
        t = table(np.array([[3.+0*self.x, self.x-.213]]))
        short = t.compare(max_splits=0, tolerance_m=1.e-6)
        self.assertFalse(short["converged"])
        self.assertEqual(short["groups"][0]["stop"], "budget")
        self.assertGreaterEqual(short["outer_m"][1], 3.)
        o = t.compare(tolerance_m=1.e-6)
        self.assertTrue(o["converged"])
        assert_allclose(o["witness_m"], [1.787, 3.], atol=1.e-10)
        self.assertTrue(t.audit(o))
        bad = copy.deepcopy(o)
        bad["groups"][0]["trace"][0][0] = 10**6
        self.assertRaises(ValueError, t.audit, bad)
        bad = copy.deepcopy(o)
        bad["outer_m"][1] -= .01
        self.assertRaises(AssertionError, t.audit, bad)

    def test_identical_and_opposite(self):
        x = self.x+.271*self.y
        t = table(np.array([[x, x, -x]]))
        for o in t.compare_all().values():
            self.assertEqual(o["splits"], 0)
            assert_allclose(o["outer_m"], 0., atol=1.e-8)

    def test_missing_and_validity(self):
        x = self.x
        p = np.array([[3.+x, 2.+x], [4.+x, x]])
        o = table(p, valid=np.array([[True, True], [True, False]])).compare()
        self.assertFalse(o["ok"])
        self.assertEqual(o["coverage"], .5)
        self.assertEqual(o["missing_edges"], [1])
        self.assertEqual(o["outer_m"][0], -np.inf)
        self.assertEqual(o["outer_m"][1], 4.5)
        p[0, 0, 0, 0] = np.nan
        self.assertFalse(table(p).compare()["ok"])
        self.assertRaises(ValueError, table, p, radius=1.1)
        self.assertRaises(ValueError, table, p, error_m=-1.)
        self.assertRaises(ValueError, ShiftTable, [-1., 1.], p, [0., 0.], [.4, .4], [0, 0], [1, 1])

    def test_independent_square_arrangement(self):
        # Enumerate all polygon vertices of the exact line arrangement in a
        # square for globally affine residuals, without using branch.py.
        rng = np.random.default_rng(831907)
        for _ in range(7):
            coeff = rng.normal(size=(4, 2, 3))
            rows = list(coeff.reshape(-1, 3))+[[1, 0, -1], [1, 0, 1], [0, 1, -1], [0, 1, 1]]
            nodes = []
            for i, line in enumerate(rows):
                for other in rows[:i]:
                    p = np.cross(line, other)
                    if abs(p[2]) > 1.e-12 and np.max(abs(p[:2])) <= abs(p[2])+1.e-12:
                        nodes.append(p/p[2])
            vals = np.abs(np.einsum("eij,kj->kei", coeff, np.array(nodes))).mean(axis=1)
            d = vals[:, 0]-vals[:, 1]
            p = np.einsum("eij,jkl->eikl", coeff, [self.x, self.y, np.ones_like(self.x)])
            o = table(p, radius=None).compare(tolerance_m=1.e-7)
            self.assertTrue(o["converged"])
            assert_allclose(o["witness_m"], [d.min(), d.max()], atol=1.e-7, rtol=0.)

    def test_disk_exact_arrangement(self):
        # Global affine pieces on a disk. Enumerate the crossing points and
        # the stationary directions of every sign pattern, independent of B&B.
        rng = np.random.default_rng(831907)
        for _ in range(80):
            r = rng.uniform(.01, 1.)
            a = rng.normal(size=(4, 3))
            normals = a[:, :2]
            corners = []
            for q in range(4):
                for m in range(q):
                    t = np.linalg.solve(normals[[q, m]], -a[[q, m], 2])
                    if np.linalg.norm(t) <= r:
                        corners.append(t)
                norm = np.linalg.norm(normals[q])
                u, d = normals[q]/norm, -a[q, 2]/norm
                if abs(d) <= r:
                    v = np.sqrt(r*r-d*d)*np.array([-u[1], u[0]])
                    corners.extend([d*u+v, d*u-v])
            for idx in range(16):
                g = np.array([2*((idx >> j) & 1)-1 for j in range(4)])@normals
                corners.append(g*r/np.linalg.norm(g))
            residual = abs(np.array(corners)@normals.T+a[:, 2])
            value = residual@np.array([.5, -.5, .5, -.5])
            true = np.array([value.min(), value.max()])
            p = np.einsum("ij,jkl->ikl", a, [self.x, self.y, np.ones_like(self.x)])
            o = table(p.reshape(2, 2, 2, 2), radius=r).compare(tolerance_m=1.e-7)
            self.assertTrue(o["converged"])
            self.assertLessEqual(o["outer_m"][0], true[0]+1.e-8)
            self.assertGreaterEqual(o["outer_m"][1], true[1]-1.e-8)
            assert_allclose(o["witness_m"], true, rtol=0., atol=1.e-7)

    def test_synthetic_disk_and_transfer(self):
        g = Grid(97, 0., 0., 1.5)
        e, s = g.es()
        h = np.stack((.1*e+.03*s, .07*e+.2*np.cos(s/7.)+.05*np.sin(.44*e)))
        m = np.ones_like(h, bool)
        pos = [[0., 0.], [29.913, 6.13], [-30., -1.3]]
        d = [6., 4.29, 7.803]
        ij = [[0, 1], [1, 2], [0, 2]]
        axis = np.linspace(-3., 3., 5)
        for kernel in ("disc", "center"):
            f = frame_offsets(g, h, m, pos, d, ij, axis, kernel=kernel)
            t = ShiftTable(axis, f["pred_m"], np.zeros(3), np.ones(3)/3.,
                           [0]*3, [0]*3, radius_m=3., valid=f["valid"], error_m=f["error_m"])
            direct = BeamPlan(g, pos, d, pairs=ij, kernel=kernel, translation_m=5.)
            for x, y in [(0., 0.), (1.5, -1.5), (-1.7, 2.1), (.22, .36)]:
                ref = np.stack([direct.pose(z, m[0], shift_es_m=(x, y))["delta_m"] for z in h], axis=1)
                diff = abs(ref-t._values(np.tile([x, y], (3, 1))))
                if x in (0., 1.5):
                    self.assertLess(diff.max(), 1.e-10)
                self.assertTrue((diff <= f["error_m"]).all())
            o = t.compare()
            self.assertTrue(t.audit(o))
            assert_allclose(o["source_gap_m"], o["gap_m"]+2.*o["source_error_m"])
        m[1, 48, 48] = False
        hole = frame_offsets(g, h, m, pos, d, ij, axis)
        assert_array_equal(hole["valid"][:, 1], [False, True, False])

    def test_random_nonaffine_disk(self):
        rng = np.random.default_rng(577)
        axis = np.linspace(-2., 2., 6)
        p = rng.normal(size=(5, 2, 6, 6))
        t = ShiftTable(axis, p, np.zeros(5), np.ones(5)/5., [0]*5, [0]*5, radius_m=1.97)
        o = t.compare(tolerance_m=1.e-5, max_splits=1200)
        self.assertTrue(t.audit(o))
        for angle in np.linspace(0., 2*np.pi, 127):
            for r in (1.97, rng.uniform(0., 1.97)):
                shift = r*np.array([np.cos(angle), np.sin(angle)])
                a, b = t.mae(np.tile(shift, (5, 1)))
                self.assertTrue(o["outer_m"][0]-1.e-8 <= a-b <= o["outer_m"][1]+1.e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
