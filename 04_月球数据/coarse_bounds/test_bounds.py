"""Synthetic width and isolation checks. No sensor files or SPICE kernels."""
from itertools import product
import unittest
from unittest.mock import Mock, patch

import numpy as np

import h2_fit as h2
from bounds import affine_width, height_cap, shrink_test, spherical_boxes


class SyntheticCamera:
    span = (0, 500)
    nl, pitch, bore, f, k = 1000, -.007, 100., 700., 1.8e-5

    @staticmethod
    def pose(line):
        return np.array([1787400., 1000., 21000.+line]), np.array(
            [[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])

    def ray(self, sample, line):
        c, r = self.pose(line)
        y = self.pitch*(sample+1-self.bore)
        d = r @ [0., y/(1+self.k*y*y), self.f]
        return h2.io.pb.Ray(c, d/np.linalg.norm(d))


class BoundsTests(unittest.TestCase):
    def test_height_twice_and_line_direction(self):
        a = [[2., 0., 1.], [0., -2., 0.]]
        w = affine_width(a, [96., 96.], 120, 400, 12, 50, 4)
        np.testing.assert_allclose(w["lower_m"], [96+260+100+4.5, 96+6+100+4.5])
        np.testing.assert_allclose(w["lower_m"], w["rect_m"])
        self.assertEqual(height_cap(454., 200., -.5), 254.)
        self.assertEqual(height_cap(150., 200., 0.), 0.)
        self.assertIsNone(height_cap(300., 200., 0.))

    def test_skew_rectangular_enclosure(self):
        a = np.array([[2., -.4, .8], [.25, 1.8, .05]])
        w = affine_width(a, [160, 160], 120, 400, -12, 61, 4)
        # Exhaust all corners of the detector rectangle under both interpretations.
        pixels = np.array(list(product([-80, 80], [-80, 80], [-60, 60]))) @ a.T
        limits = np.array([pixels.min(0)-4.5, pixels.max(0)+4.5])
        corners = np.array(list(product(*limits.T)))
        points = np.vstack([np.linalg.solve(a[:, :2], (corners+[0., offset]-a[:, 2]*h).T).T
                            for offset, h in product((0., -12.), (-200., 200.))])
        np.testing.assert_allclose(np.ptp(points, axis=0)+122, w["rect_m"])
        self.assertTrue(np.all(w["lower_m"] <= w["rect_m"]+1.e-10))
        self.assertGreater(abs(w["line_shift_m"][0]), 0.)

    def test_unstable_camera(self):
        with self.assertRaises(ValueError):
            affine_width([[1., 0., 1.], [1., 0., 1.]], [1, 1], 2, 2, 0, 50, 4)

    def test_enclosure_contains_interior_rays(self):
        cam = SyntheticCamera()
        for bias in (12, -12, 0):
            inner, box = spherical_boxes(cam, [8, 50, 350, 70], bias, [1735300., 1735700.], 0.)
            self.assertLessEqual(inner[1]-inner[0], box[1]-box[0])
            for line, sample, r in product((50., 57.5, 69., 50.-bias, 69.-bias),
                                           np.linspace(7.5, 349.49, 15), np.linspace(1735300, 1735700, 7)):
                x, y, z = cam.ray(sample, line).intercept(r)
                lon, lat = np.degrees([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))])
                self.assertTrue(box[0] <= lon <= box[1] and box[2] <= lat <= box[3])

    def test_strict_shrink(self):
        box = [1., 1.01, 2., 2.01]
        full = shrink_test(box, [0., 3., 0., 3.], 61, 1735000.)
        with self.assertRaises(ValueError):
            shrink_test(box, full, 61, 1735000.)
        shrink_test(box, full, 60, 1735000.)

    def test_no_coordinate_bypass(self):
        with patch.object(h2.io.pb, "geocentric") as convert, self.assertRaises(ValueError):
            h2._site(1., 2., [1., 3., 1., 3.])
        convert.assert_not_called()
        self.assertFalse(h2._subset([2, 3, 11, 8], [1, 1, 10, 10]))

    def test_grid(self):
        offsets = h2.enu_offsets()
        self.assertEqual((len(offsets), len(set(offsets))), (81, 81))
        self.assertEqual(offsets[0], (0, 0, -48, 48))
        self.assertEqual(offsets[-1], (8, 8, 48, -48))
        self.assertEqual(offsets[40], (4, 4, 0, 0))

    def test_only_h2_levels_and_no_parameter_changes(self):
        for peak, expected in ((-1901.3, "ok"), (-1955., "h2_edge"), (-1841., "h2_edge")):
            seen = []

            def fake_score(proj, heights, layer):
                seen.extend(heights)
                scale = [3., 1., .6][layer]
                z = np.exp(-((heights-peak)/scale)**2)
                for alt in (-1931., -1861.):
                    z = np.maximum(z, .3*np.exp(-((heights-alt)/scale)**2))
                return z, np.full(len(z), .1)

            with patch.object(h2.sweep, "score", side_effect=fake_score):
                r = h2._search([Mock(max_px=0.), Mock(max_px=0.)])
            self.assertEqual(r["status"], expected)
            self.assertEqual((min(seen), max(seen)), (-1960., -1840.))
            self.assertEqual((h2.sweep.LOW, h2.sweep.HIGH), (-2100, -1700))

    def test_reject_before_image_access(self):
        with patch.object(h2.io, "load_view") as load, patch.object(h2, "inputs",
                side_effect=RuntimeError("drift")), self.assertRaises(RuntimeError):
            h2.run_fit(".", images=True)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
