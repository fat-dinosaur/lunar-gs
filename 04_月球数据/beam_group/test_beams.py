"""E008 checks on artificial charts only. Run from the worktree root."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beam_group import BeamPlan, Grid


class Beams(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(97, 359.999, 12., 1.5)
        self.e, self.s = self.grid.es()
        self.h = 5.+.1*self.e-.04*self.s
        self.valid = np.ones_like(self.h, bool)
        self.p = [[0., 0.], [36., 0.]]

    def test_coordinates_sign_pairs_and_baseline(self):
        lon, lat = self.grid.lonlat()
        assert_allclose(self.grid.to_es(lon, lat), (self.e, self.s), atol=1.e-8)
        pos = [[-50., 0.], [50., 0.], [50., 20.], [50., 19.999]]
        pairs = [[1, 0], [1, 2], [1, 3], [0, 2]]
        o = BeamPlan(self.grid, pos, [4., 5., 6., 8.], pairs=pairs).apply(self.h, self.valid)
        assert_array_equal(o["in_band"], [True, True, False, False])
        assert_allclose(o["delta_m"], [-10., -.8, -.04*19.999, 9.2], atol=1.e-11)
        self.assertTrue(o["ok"])

    def test_hinge_uniform_and_truncated_gaussian(self):
        for kernel in ("disc", "gaussian", "center"):
            d = np.array([4., 5.217, 8.])
            plan = BeamPlan(self.grid, [[0., -23.8], [0., .133], [0., 28.]], d, kernel=kernel)
            out = plan.apply(abs(self.e), self.valid)
            sigma = d/4.
            k = math.sqrt(math.pi/2)*math.erf(3/math.sqrt(2))
            expected = dict(center=np.zeros(3), disc=2*d/(3*np.pi),
                            gaussian=2/np.pi*sigma*(k-3*np.exp(-4.5))/(1-np.exp(-4.5)))
            assert_allclose(out["value_m"], expected[kernel], atol=1.e-11, rtol=0)
            self.assertLess(out["mass_error"], 1.e-11)

    def test_common_translation_counterexample(self):
        p = BeamPlan(self.grid, self.p, [4., 8.], translation_m=10.)
        o = p.apply(.1*self.e, self.valid)
        assert_allclose(o["separate_m"][0], [1.6, 5.6], atol=1.e-7, rtol=0)
        assert_allclose(o["shared_m"][0], [3.6, 3.6], atol=1.e-7, rtol=0)
        for t in ([10., 0.], [-10., 0.], [6., 8.]):
            w = p.pose(.1*self.e, self.valid, shift_es_m=t)
            assert_allclose(w["delta_m"], 3.6, atol=1.e-11)

    def test_rotation_and_independent_reachability(self):
        # At zero angle the positive extreme is interior. A different pivot
        # changes the point heights but cannot change the affine difference.
        for origin in ([0., 0.], [12.3, 3.1]):
            plan = BeamPlan(self.grid, self.p, 6., translation_m=3., rotation_deg=20.,
                            pivot_es_m=origin, independent_m=[.3, .7])
            o = plan.apply(.1*self.e, self.valid)
            true = [3.6*np.cos(np.radians(20.))-.1, 3.7]
            assert_allclose(o["shared_m"][0], true, atol=1.e-7, rtol=0.)
            for k, angle in enumerate([20., 0.]):
                u = np.array([[.3, 0.], [-.7, 0.]])*(1.-2*k)
                w = plan.pose(.1*self.e, self.valid, angle_deg=angle, errors_es_m=u)
                assert_allclose(w["delta_m"], true[k], atol=1.e-11)
                if k == 0:
                    self.assertGreater(w["centers_es_m"][1, 1], 0.)
        self.assertRaises(ValueError, plan.pose, self.h, self.valid, shift_es_m=[3., 1.])
        self.assertRaises(ValueError, plan.pose, self.h, self.valid, angle_deg=20.01)
        self.assertRaises(ValueError, plan.pose, self.h, self.valid, errors_es_m=[[.31, 0.], [0., 0.]])

    def test_periodic_nonplanar_cancellation(self):
        h = np.sin(self.e*np.pi/6)+.3*np.cos(self.s*np.pi/9)
        pos = [[-18.213, .15], [17.787, .15]]
        plan = BeamPlan(self.grid, pos, 6., translation_m=12.)
        o = plan.apply(h, self.valid)
        self.assertGreater(np.ptp(o["separate_m"]), 4.)
        self.assertLess(np.ptp(o["shared_m"]), 1.e-7)
        assert_allclose(plan.pose(h, self.valid, shift_es_m=[7., -8.])["delta_m"], 0., atol=1.e-12)

    def test_partial_failure_strict_tangent_and_mask(self):
        h = self.h
        p = BeamPlan(self.grid, [[-30., 0.], [0., 0.], [30., 0.]], 6., translation_m=6.)
        hole = (self.e == 40.5) & (self.s == 0.)  # nearest invalid cell is 9 m away
        for z, m in [(h, ~hole), (np.where(hole, np.nan, h), self.valid),
                     (np.ma.array(h, mask=hole), self.valid), (h, np.ma.array(self.valid, mask=hole))]:
            o = p.apply(z, m)
            self.assertFalse(o["ok"])
            assert_array_equal(o["full"], [True, True, False])
            assert_array_equal(o["pair_ok"], [True, False, False])
            self.assertTrue(np.isnan(o["shared_m"][1:]).all())
            self.assertTrue(np.isnan(o["delta_m"][1:]).all())
            self.assertTrue(np.isfinite(o["delta_m"][0]))
            self.assertEqual(o["reason"][2], "missing")
            self.assertFalse(p.pose(z, m, shift_es_m=[-6., 0.])["ok"])
        assert_array_equal(p.apply(h, ~self.valid)["reason"], ["empty"]*3)

    def test_boundary_and_enclosing_rotation_disk(self):
        plan = BeamPlan(self.grid, [[69., 0.], [68.9999, 0.]], 6.)
        assert_array_equal(plan.apply(self.h, self.valid)["full"], [False, True])
        plan = BeamPlan(self.grid, self.p, 6., translation_m=100.)
        self.assertTrue(np.isnan(plan.apply(self.h, self.valid)["value_m"]).all())
        # The actual short arc fits. Its conservative chord-radius disk does not.
        x = BeamPlan(self.grid, [[67., 0.], [0., 0.]], 4., rotation_deg=5.)
        assert_array_equal(x.apply(self.h, self.valid)["full"], [False, True])

    def test_quadratic_mean_and_batch(self):
        for n in (97, 129):
            for step in (1.5, 2.):
                g = Grid(n, 0., 0., step)
                e, s = g.es()
                h = .003*e**2-.001*s**2
                c = np.array([[.13, .279], [29.15, -31.7]])
                d = np.array([4.128, 7.995])
                p = BeamPlan(g, c, d)
                rows = p.apply_many(np.stack([h, h+1]), np.ones((2, n, n), bool))
                truth = .003*c[:, 0]**2-.001*c[:, 1]**2+.004*(d/2)**2/8
                self.assertLess(np.max(abs(rows[0]["value_m"]-truth)), .006*step**2/4)
                assert_allclose(rows[0]["delta_m"], rows[1]["delta_m"], atol=1.e-11)

    def test_both_bounds_contain_noninteger_pose(self):
        rng = np.random.default_rng(827927)
        h = rng.normal(size=self.h.shape)
        for kernel in ("disc", "gaussian", "center"):
            plan = BeamPlan(self.grid, [[-18.31, 7.1], [4.158, -6.81], [23.11, -.33]],
                            [4., 6., 7.88], kernel=kernel, translation_m=8., rotation_deg=13.,
                            independent_m=1., pairs=[[2, 0], [0, 2], [0, 1]])
            out = plan.apply(h, self.valid)
            for prefix in ("", "translation_"):
                joint, separate = out[prefix+"shared_m"], out[prefix+"separate_m"]
                assert_allclose(joint[0], -joint[1, ::-1], atol=1.e-10)
                self.assertTrue((joint[:, 0] >= separate[:, 0]).all())
                self.assertTrue((joint[:, 1] <= separate[:, 1]).all())
                for _ in range(10):
                    angle = rng.uniform(-np.pi, np.pi, 4)
                    xy = np.column_stack([np.cos(angle), np.sin(angle)])
                    o = plan.pose(h, self.valid, shift_es_m=8*xy[0],
                                  angle_deg=0. if prefix else rng.uniform(-13., 13.),
                                  errors_es_m=None if prefix else xy[1:])
                    self.assertTrue((joint[:, 0] <= o["delta_m"]).all())
                    self.assertTrue((o["delta_m"] <= joint[:, 1]).all())

    def test_zero_motion_and_tighter_overlay(self):
        h = np.sin(self.e*.79)+np.cos(self.s*.157)
        p = [[0., .2], [24.7, 3.14]]
        frozen = BeamPlan(self.grid, p, 4.8).apply(h, self.valid)
        self.assertLess(np.ptp(frozen["shared_m"]), 1.e-7)
        for q in [1, 5]:
            plain, tight = [BeamPlan(self.grid, p, 4.8, translation_m=6., divisions=q,
                                    overlay=flag).apply(h, self.valid) for flag in (False, True)]
            self.assertLessEqual(np.ptp(tight["shared_m"]), np.ptp(plain["shared_m"])+1.e-11)

    def test_invalid_input(self):
        for kw in [dict(kernel="raw"), dict(pairs=[[0, 0]]), dict(pairs=[[1, -1]]),
                   dict(independent_m=-1.), dict(rotation_deg=181.), dict(translation_m=np.inf),
                   dict(divisions=0), dict(pivot_es_m=[0.])]:
            self.assertRaises(ValueError, BeamPlan, self.grid, self.p, 4., **kw)
        self.assertRaises(ValueError, BeamPlan, self.grid, self.p, [4.])
        self.assertRaises(ValueError, BeamPlan, self.grid, self.p, 0.)
        plan = BeamPlan(self.grid, self.p, 6.)
        self.assertRaises(ValueError, plan.apply, self.h, self.h)
        self.assertRaises(ValueError, plan.apply, self.h[:, 1:], self.valid)
        self.assertRaises(ValueError, plan.apply, self.h-2.e6, self.valid)
        self.assertRaises(ValueError, plan.apply_many, self.h, self.valid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
