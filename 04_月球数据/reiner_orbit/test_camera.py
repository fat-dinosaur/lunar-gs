"""Purely artificial tests. No SPICE bindings, network or regional inputs."""
import math
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from audit import IDS, MID, Rig, INTERVALS, records, run
from runtime import R, pair, build, project, envelope, world, local, esu, jacobian
from support import visible, corners, windows


class OfflineCameraTests(unittest.TestCase):
    def test_time_origin_and_axes(self):
        with pair(records(), Rig(), INTERVALS) as cams:
            self.assertEqual(tuple(cams), IDS)
            self.assertEqual(set(cams.model.SCENES), set(IDS))
            for c in cams.values():
                self.assertAlmostEqual(c.et(-.5)-c.preroll, 1024*.0010045)
                self.assertAlmostEqual(c.et(0.)-c.preroll, 1024.5*.0010045)
                self.assertAlmostEqual(c.et(52223.5)-c.et(-.5), 52224*.0010045)
                assert_allclose(c.project(world(0, 0)), [2547, MID], atol=1.e-7, rtol=0.)
                self.assertGreater(c.project(world(.01, 0))[0], 2547)
                self.assertGreater(c.project(world(0, .01))[1], MID)
        with self.assertRaises(ValueError):
            project(cams, 0, 0)

    def test_clock_metadata_rejection(self):
        for key, value in [("FRAME_ID", "RIGHT"), ("CROSSTRACK_SUMMING", "2"),
                           ("PRODUCT_ID", IDS[1]), ("PRODUCT_VERSION_ID", "v2.0"),
                           ("LINE_EXPOSURE_DURATION", "1 <s>"), ("LINE_EXPOSURE_DURATION", "NaN <ms>"),
                           ("START_TIME", "2000-01-01T00:00:01"),
                           ("SPACECRAFT_CLOCK_STOP_COUNT", "1/1053:00000")]:
            rows = records()
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError), pair(rows, Rig(), INTERVALS):
                self.fail("should not enter invalid pair")

    def test_missing_gap_and_overlap(self):
        for obj in INTERVALS:
            for spans in ([], [(999., 1020.), (1021., 1060.), (1999., 2060.)],
                          INTERVALS[obj]+[(1002., 1050.)], [(999., 1060.)]):
                times = dict(INTERVALS)
                times[obj] = spans
                with self.assertRaises(ValueError), pair(records(), Rig(), times):
                    self.fail("invalid coverage")

    def test_bad_pose_and_head(self):
        class Reflected(Rig):
            def pxform(self, *args):
                return -super().pxform(*args)
        class Wrong(Rig):
            optical = dict(Rig.optical, BORESIGHT_SAMPLE=[2496.])
        for obj in (Reflected(), Wrong()):
            with self.assertRaises(ValueError), pair(records(), obj, INTERVALS):
                self.fail("invalid orientation or optics")

    def test_half_open_and_outside(self):
        with pair(records(), Rig(), INTERVALS) as cams:
            for c in cams.values():
                self.assertTrue(c.inside(39.5, -.5))
                self.assertTrue(c.inside(5039, 52223))
                self.assertFalse(c.inside(5039.5, MID))
                self.assertFalse(c.inside(40, 52223.5))
                with self.assertRaises(ValueError):
                    c.ray(39, MID)
            views = project(cams, 0, 0)
            views[IDS[0]]["sample"] = 39.5+64
            self.assertTrue(visible(cams, views, 64))
            views[IDS[0]]["sample"] = 5039.5-64
            self.assertFalse(visible(cams, views, 64))
            outer = project(cams, 0, 0, 11000)
            self.assertTrue(all(not v["inside"] and v["sample"] is not None for v in outer.values()))
            missed = project(cams, 0, 10)
            self.assertTrue(all(not v["inside"] and v["line"] is None for v in missed.values()))
            self.assertEqual(len(envelope(cams, 0, 0, [-1, 0, 1])), 3)
            with self.assertRaises(ValueError):
                envelope(cams, 0, 0, [])

    def test_analytic_jacobian(self):
        # At the boresight, the distortion derivative is unity.
        scale = 699.62/.007/(60000.**2+18000.**2)
        with pair(records(), Rig(), INTERVALS) as cams:
            for c, sign in zip(cams.values(), [1, -1]):
                expected = [[scale*60000., 0., sign*scale*18000.], [0., -1/1.1, 0.]]
                # The exact derivative and the 4 m secant differ by O(step**2).
                d4, d2, d1 = [jacobian(c, world(0, 0), step) for step in (4., 2., 1.)]
                errors = [np.max(abs(d-expected)) for d in (d4, d2, d1)]
                for x, y in zip(errors, errors[1:]):
                    self.assertTrue(3.8 < x/y < 4.2)
                assert_allclose(d1, expected, atol=5.e-9, rtol=0.)
                assert_allclose((4*d2-d4)/3, expected, atol=5.e-10, rtol=0.)

    def test_local_mapping(self):
        assert_allclose(world([0, 90], 0), [[R, 0, 0], [0, R, 0]], atol=1.e-8)
        point = world(0, 0)
        basis = esu(point)
        self.assertAlmostEqual(np.linalg.det(basis), -1)
        delta = basis.T@(local(5., 6., 7., origin=(0, 0))-point)
        assert_allclose(delta, [5., -6., 7.], atol=1.e-4)
        for lon, lat in corners(0, 0, 87):
            self.assertAlmostEqual(np.linalg.norm(world(lon, lat)-point), math.sqrt(2)*87, places=5)
        with self.assertRaises(ValueError):
            esu(world(0, 90))

    def test_grid_adapter_and_isolation(self):
        def grid(lon, lat):
            p = world(lon, lat)
            return SimpleNamespace(r=R, point=p, axes=esu(p))
        stub = SimpleNamespace(Grid=grid, Lines=lambda g, c, half: (c.pid, g.r, half))
        with pair(records(), Rig(), INTERVALS) as a:
            with pair(records()[::-1], Rig(), INTERVALS) as b:
                self.assertIsNot(a.model, b.model)
                self.assertEqual(build(stub, b, 0., 0.), tuple((p, R, 245) for p in IDS[::-1]))
            self.assertEqual(list(a.model.SCENES), list(IDS))

    def test_two_windows_and_missed_gap(self):
        possible = lambda h: -3.2 <= h <= -.4 or 2. <= h < 3.9
        spans = windows(list(range(-5, 6)), possible)
        self.assertEqual(len(spans), 2)
        self.assertTrue(all(possible(v) for span in spans for v in span))
        self.assertEqual(windows([0, 1], lambda h: not .4 < h < .6), [[0, 1]])

    def test_audit(self):
        r = run()
        self.assertEqual(r["rays"], 30)
        self.assertAlmostEqual(r["zero_angle_deg"], 2*math.degrees(math.atan(.3)))
        self.assertEqual(r["triangulations"], 43)
        checks = r["support"]["checks"]
        self.assertTrue(all(x["zero"] and x["stable_vs_500m"] for x in checks.values()))
        self.assertEqual(checks["five_64px"]["count"], 40)


if __name__ == "__main__":
    unittest.main(verbosity=2)
