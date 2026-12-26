"""Run with Python from this directory or repository root. No external imagery needed."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from freeze_gb import centres
from gb_context import PIDS, PRIMARY, SECONDARY, TileRejected, allowed, policy, site_for
import gb_search
import gb_tiles


class GeometryTests(unittest.TestCase):
    def test_frozen(self):
        policy()
        self.assertEqual(len(centres()), 35)
        self.assertEqual(site_for(102.510, 36.205)["id"], "GB18")
        with self.assertRaisesRegex(TileRejected, "outside_frozen_centres"):
            site_for(102.510, 36.150)
        with self.assertRaises(TileRejected):
            site_for(np.nan, 36.205)
        for pid, lo in zip(PIDS, (41088, 41600, 3840, 3072)):
            allowed(pid, lo, lo+2560)
            for i, j in ((lo-1, lo+3), (lo+1, lo+2561), (lo+3, lo+1)):
                with self.assertRaises(TileRejected):
                    allowed(pid, i, j)

    def test_ineligible_never_opens(self):
        with patch("gb_tiles.raw_strip", side_effect=AssertionError("read")):
            reader = gb_tiles._Reader((None, {}, None, None, None, None, None), "local", None)
            with self.assertRaises(TileRejected):
                reader.read(102.51, 36.15)
            with self.assertRaises(TileRejected):
                reader.read_2010(102.51, 36.15)
            for ids in (SECONDARY, PRIMARY[::-1], (PRIMARY[0], SECONDARY[0])):
                with self.assertRaises(ValueError), gb_tiles.open_tiles("unused", pids=ids):
                    pass

    def test_interpolation(self):
        image = np.arange(100*120, dtype=np.int16).reshape(100, 120)
        x, y = np.array([30.25]), np.array([1020.75])
        self.assertAlmostEqual(float(gb_search.sample((1000, image), x, y)[0]), 30.25+120*20.75)
        image[21, 31] = -32768
        with self.assertRaisesRegex(TileRejected, "invalid_dn"):
            gb_search.sample((1000, image), x, y)
        with self.assertRaisesRegex(TileRejected, "search_outside_strip"):
            gb_search.sample((1000, image), x, y-500.)

    def test_line_sign(self):
        class Dummy:
            pid, span, nl = PRIMARY[0], (24, 5024), 52224
            def inside(self, s, l):
                return 24 <= s < 5024 and 0 <= l < self.nl
            def ray(self, s, l):
                return s, l
            def project(self, p):
                return p
        c = gb_tiles._Camera(Dummy(), 7.5)
        self.assertEqual(c.project((100, 42000)), (100, 42007.5))
        self.assertEqual(c.ray(100, 42007.5), (100, 42000))
        with self.assertRaises(TileRejected):
            c.ray(100, 41089)

    def test_reverse_search_and_mask(self):
        # Synthetic common plane with +0.5, -0.5 px/m motion, unknown -5 px half shift.
        h, delta = 1478., -5.
        a = gaussian_filter(np.random.default_rng(74).normal(size=(220, 1000)), 1.1)
        a = (5000+1700*a).astype(np.int16)
        b = np.roll(a, (int(-2*delta), int(1250-h)), axis=(0, 1))
        knots = np.zeros((31, 2, 2, 3))
        knots[:, :, :2, :2] = np.eye(2)*1.6
        knots[:, :, 0, 2] = 500+np.arange(-750, 751, 50)[:, None]*[.5, -.5]
        knots[:, :, 1, 2] = 110
        result = gb_search.fit(knots, [(0, a), (0, b)], 0.)
        self.assertEqual((result["height_m"], result["delta_px"]), (h, delta))
        a[:] = 321
        with self.assertRaisesRegex(TileRejected, "weak_ncc"):
            gb_search.fit(knots, [(0, a), (0, b)], 0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
