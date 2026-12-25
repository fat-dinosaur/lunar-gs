"""In-memory regression and negative controls. No primary repository required."""

import math
import unittest

import numpy as np

from audit_e000 import (
    FIELDS, bilinear, blur, check_design, close, depth_measure, distance, error,
    make_texture, physics, render_pair, verify_summary,
)


class Validation(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(roles={"evaluation": ["texture-3"]}, diameter_m=[4], half_angles_deg=[0])
        self.r = dict(zip(FIELDS, (3, 4, 0, 0.5, 0, 0.5, 0.25, 0.501, 0)))
        self.summary = dict(n=1, nadir_max_abs=0, max_mc_gap=0.001, curve=[
            dict(n=1, diameter_m=4, half_angle_deg=0, median_error=0.5, median_lower_bound_m=0.25)
        ])

    def test_duplicate_foreign_missing_and_nonfinite(self):
        for rows in ([self.r, self.r], [self.r | {"seed": 4}], [],
                     [self.r | {"monte_carlo_error": np.nan}]):
            with self.assertRaises(ValueError):
                check_design(self.cfg, rows)

    def test_bad_design_or_alias(self):
        for label in ("texture-3", "texture-03", "texture-3-extra", "other-3"):
            self.cfg["roles"]["development"] = [label]
            with self.assertRaises(ValueError):
                check_design(self.cfg, [self.r])
        self.cfg["roles"].pop("development")
        self.cfg["half_angles_deg"] = [0, 0.0001]
        with self.assertRaisesRegex(ValueError, "streams"):
            check_design(self.cfg, [self.r, self.r | {"half_angle_deg": 0.0001}])

    def test_summary_checks_value_not_just_count(self):
        _, t = check_design(self.cfg, [self.r])
        verify_summary(self.cfg, t, self.summary)
        self.summary["curve"][0]["median_error"] = 0.49
        with self.assertRaises(ValueError):
            verify_summary(self.cfg, t, self.summary)

    def test_tiny_tail_is_not_zero(self):
        p = error(30.)
        self.assertTrue(0 < p < 1e-49)
        with self.assertRaises(ValueError):
            close(0, p)
        self.assertEqual(error(0), 0.5)
        self.assertAlmostEqual(error(2), 0.15865525393145707)


class Model(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(n=32, gsd_m=0.5, depth_ratio=0.13, sun_elevation_deg=42,
                        texture_sd=0.12, subpixels=3, detector_sigma_px=0.65,
                        half_angles_deg=[0, 16])

    def test_physics_excludes_grazing_light_or_fold(self):
        self.assertGreater(physics(self.cfg)["min_projection_derivative"], 0.8)
        for c in (dict(sun_elevation_deg=10), dict(half_angles_deg=[80])):
            with self.assertRaises(ValueError):
                physics(self.cfg | c)

    def test_periodic_interpolation_and_blur(self):
        tex = np.arange(9).reshape(3, 3)
        self.assertEqual(bilinear(tex, np.array(0.), np.array(0.), 1), 4)
        self.assertEqual(bilinear(tex, np.array(1.5), np.array(-1.), 1), 1)
        for periodic in (True, False):
            np.testing.assert_allclose(blur(np.ones((5, 8)), 0.65, periodic), 1)

    def test_zero_relief_equal_at_oblique_angle_and_new_sun(self):
        c = self.cfg | {"depth_ratio": 0}
        tex, center = make_texture(c, 9)
        p, m = render_pair(c, tex, center, 4, -16, solar=65)
        np.testing.assert_allclose(p, m, rtol=0., atol=1e-15)
        self.assertEqual(depth_measure(c, center, 4)[0], 0)

    def test_centre_nadir_and_duplicate_views(self):
        tex, _ = make_texture(self.cfg, 9)
        center = (0.25, 0.25)
        p, m = render_pair(self.cfg, tex, center, 4, 0)
        np.testing.assert_array_equal(p, m)
        p, m = render_pair(self.cfg, tex, center, 4, 8)
        d = distance(p, m, 0.015)
        self.assertGreater(d, 0)
        self.assertAlmostEqual(distance(np.stack([p, p]), np.stack([m, m]), 0.015),
                               math.sqrt(2) * d)


if __name__ == "__main__":
    unittest.main()
