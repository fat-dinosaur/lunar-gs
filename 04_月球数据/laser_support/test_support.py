"""Synthetic checks only. Run directly or by unittest discovery."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from laser_support import Grid, Plan, eight_offsets, score_many


class Support(unittest.TestCase):
    def setUp(self):
        self.g = Grid(97, 359.999, 12.)
        self.e, self.s = self.g.es()
        self.valid = np.ones_like(self.e, bool)

    def test_chart_and_directions(self):
        lon, lat = self.g.lonlat()
        self.assertTrue(lon[48, -1] < .01)
        self.assertTrue(lat[49, 48] < lat[48, 48])
        assert_allclose(self.g.to_es(lon, lat), (self.e, self.s), atol=1.e-8, rtol=0.)
        offsets = eight_offsets()
        assert_allclose(offsets[::2], [[50, 0], [0, 50], [-50, 0], [0, -50]])
        assert_allclose(np.hypot(*offsets.T), 50.)
        assert_allclose(offsets[1], np.full(2, 50./np.sqrt(2)))

    def test_bad_inputs(self):
        for args in [(96, 0, 0), (97, 0, 90), (97, np.nan, 5), (3, 0, 0, 0.)]:
            self.assertRaises(ValueError, Grid, *args)
        for kwargs in [dict(diameter_m=[]), dict(diameter_m=0.), dict(diameter_m=np.nan),
                       dict(offsets_es_m=[1, 2]), dict(sigma_mode="bad"), dict(guard_m=-1.)]:
            self.assertRaises(ValueError, Plan, self.g, **kwargs)
        p = Plan(self.g, 40., offsets_es_m=[])
        self.assertRaises(ValueError, p.apply, self.e, self.e)
        self.assertRaises(ValueError, p.apply, self.e, self.valid[1:])
        self.assertRaises(ValueError, p.apply, self.e-2.e6, self.valid)
        self.assertRaises(ValueError, p.apply_many, self.e, self.valid)
        self.assertRaises(ValueError, score_many, self.g, self.e[None], self.valid[None], [31, 32])

    def test_arbitrary_rotation_affine_exact_extrema(self):
        grid = Grid(129, 23., -18.)
        e, s = grid.es()
        for angle, mode in [(0., "moment"), (18.67, "fwhm"), (276.711, "moment")]:
            a, b = .135*np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            h = 7.1+a*e+b*s
            p = Plan(grid, [37.19627, 50.], offsets_es_m=eight_offsets(50., angle+9.81), sigma_mode=mode)
            o = p.apply(h, np.ones_like(h, bool))
            self.assertTrue(o["ok"].all())
            expected = 7.1+o["offsets_es_m"]@np.array([a, b])
            for name, r in (("center", 0.), ("disc", .5*p.d[:, None]), ("gaussian", 3*p.sigma[:, None])):
                assert_allclose(o[name+"_m"], np.vstack([expected]*2), atol=1.e-10, rtol=0.)
                if name != "center":
                    assert_allclose(o[name+"_min_m"], expected-.135*r, atol=1.e-10, rtol=0.)
                    assert_allclose(o[name+"_max_m"], expected+.135*r, atol=1.e-10, rtol=0.)
                    self.assertLess(o[name+"_residual_amplitude_m"].max(), 1.e-10)
            assert_allclose(o["shifted_center_min_m"], 7.1-.135*50.)
            assert_allclose(o["guarded_disc_max_m"], 7.1+.135*(50.+.5*p.d))
            self.assertLess(o["plane"]["amplitude_m"], 1.e-10)
            self.assertLess(p.max_mass_error, 1.e-10)

    def test_quadratic_smooth_bound(self):
        p = Plan(self.g, [30., 40., 49.9997], offsets_es_m=eight_offsets(50., 11.77))
        for theta in np.radians([0., 13.724, 45., 89.1, 157.223]):
            def z(x, y):
                u, v = np.cos(theta)*x+np.sin(theta)*y, -np.sin(theta)*x+np.cos(theta)*y
                return 5.+.5*(.006*u**2-.002*v**2)

            o = p.apply(z(self.e, self.s), self.valid)
            center = z(*o["offsets_es_m"].T)
            trace = .004
            truth = dict(center=0., disc=trace*(p.d[:, None]/2.)**2/8.,
                         gaussian=.5*trace*p.sigma[:, None]**2*(1-4.5/np.expm1(4.5)))
            for key, correction in truth.items():
                self.assertLess(np.max(abs(o[key+"_m"]-(center+correction))), .006*self.g.step_m**2/4+1.e-10)

    def test_residual_definition_and_tilt_invariance(self):
        z = 7.*np.sin(.17*self.e)*np.cos(.42*self.s)
        self.valid[:4] = False
        p = Plan(self.g, 40.)
        a, b = [p.apply(h, self.valid) for h in (z, z+.52*self.e-.1*self.s-10.)]
        self.assertTrue(a["ok"][0])
        for key in ("amplitude_m", "ptp_m", "rms_m", "p95_minus_p05_m"):
            assert_allclose(a["plane"][key], b["plane"][key], atol=1.e-11)
        self.assertEqual(a["plane"]["ptp_m"], 2*a["plane"]["amplitude_m"])
        for key in ("disc", "gaussian"):
            assert_allclose(a[key+"_residual_amplitude_m"], b[key+"_residual_amplitude_m"], atol=1.e-11)
        self.assertAlmostEqual(a["disc_m"][0, 0]-b["disc_m"][0, 0], 10.)

    def test_hole_between_spokes(self):
        self.valid[61, 80] = False
        o = Plan(self.g, 30.).apply(self.e, self.valid)
        self.assertTrue(o["gaussian_full"].all())
        self.assertTrue(o["guarded_disc_full"][0])
        self.assertFalse(o["guarded_gaussian_full"][0])
        self.assertFalse(o["ok"][0])
        self.assertEqual(o["reason"][0], "missing")
        for key in ("center_m", "disc_m", "gaussian_m", "disc_min_m", "guarded_gaussian_max_m"):
            self.assertTrue(np.isnan(o[key]).all())

    def test_tangencies_and_mixed_success(self):
        d = (96.-50.)/.75
        o = Plan(self.g, [d-1.e-5, d, d+1.e-5, 37.]).apply(self.s, self.valid)
        assert_array_equal(o["ok"], [True, False, False, True])
        assert_array_equal(o["reason"], ["", "edge", "edge", ""])
        assert_allclose(o["disc_m"][[0, 3]], np.vstack([o["offsets_es_m"][:, 1]]*2), atol=1.e-10)
        self.valid[48, 89] = False  # E=82, nearest invalid cell at E=80
        o = Plan(self.g).apply(self.e, self.valid)
        assert_array_equal(o["ok"], [False, True, False])
        self.assertAlmostEqual(o["clearance_m"][0], 80.)
        self.assertTrue(np.isnan(o["gaussian_m"][[0, 2]]).all())
        self.assertFalse(o["gaussian_full"][0, 1])

    def test_empty_collinear_nonfinite_and_ma(self):
        p = Plan(self.g, 30., offsets_es_m=[], guard_m=0.)
        o = p.apply(self.e, ~self.valid)
        self.assertFalse(o["plane"]["ok"])
        self.assertEqual(o["reason"][0], "empty")
        o = p.apply(self.e, self.e == 0.)
        self.assertFalse(o["plane"]["ok"])
        self.assertTrue(np.isnan(o["plane"]["rms_m"]))
        flag = (self.e == 2.) & (self.s == -2.)
        for h, valid in [(np.where(flag, np.inf, self.e), self.valid),
                         (np.ma.array(self.e, mask=flag), self.valid),
                         (self.e, np.ma.array(self.valid, mask=flag))]:
            o = p.apply(h, valid)
            self.assertFalse(o["center_full"][0, 0])
            self.assertFalse(o["ok"][0])
            self.assertEqual(o["plane"]["count"], self.e.size-1)

    def test_small_off_grid_no_interior_vertex_and_point_guard(self):
        z = np.abs(self.e-self.s)
        p = Plan(self.g, .2, offsets_es_m=[[.75, .75]], guard_m=0.)
        o = p.apply(z, self.valid)
        self.assertAlmostEqual(o["effective_guard_m"], np.hypot(.75, .75))
        assert_allclose(o["disc_max_m"], .1*np.sqrt(2.), atol=1.e-10)
        assert_allclose(o["disc_min_m"], 0., atol=1.e-10)
        assert_allclose(o["disc_m"], np.sqrt(2.)*.1*4/(3*np.pi), atol=1.e-10)
        o = Plan(self.g, 40., offsets_es_m=[], guard_m=0.).apply(z, self.valid)
        self.assertEqual(o["shifted_center_min_m"][0], 0.)
        self.assertEqual(o["shifted_center_max_m"][0], 0.)

    def test_score_batch_repeats_order_and_no_quantization(self):
        z = np.stack([self.e**2+i for i in range(4)])
        masks = np.stack([self.valid]*len(z))
        masks[2, 48, 48] = False
        d = [37.313002, 37.313001, 37.313002, 37.313002]
        results = score_many(self.g, z, masks, d, offsets_es_m=[])
        assert_array_equal([r["diameter_m"][0] for r in results], d)
        assert_array_equal([r["ok"][0] for r in results], [True, True, False, True])
        means = [r["disc_m"][0, 0]-i for i, r in enumerate(results)]
        self.assertGreater(means[0]-means[1], 1.e-6)
        self.assertAlmostEqual(means[0], means[3])
        p = Plan(self.g, d[:2], offsets_es_m=[])
        grid_results = p.apply_many(z, masks)
        for i, row in enumerate(grid_results):
            j = 1 if i == 1 else 0
            assert_allclose(row["gaussian_m"][j], results[i]["gaussian_m"][0], equal_nan=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
