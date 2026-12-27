"""Single-process offline tests using only registered cameras and synthetic coordinates."""
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repeat_projection import build, intersect, pair, rays
from repeat_projection._source import geometry as geo
from repeat_projection.validate import edges, point


class Project(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = build("primary", "B")
        cls.cam = next(iter(cls.models.values()))

    def test_identity_and_lifetime(self):
        self.assertEqual(tuple(self.models), tuple(geo.identifiers("primary", "B")))
        self.assertEqual(geo.sp.ktotal("ALL"), 0)
        with self.assertRaises(ValueError):
            build("other", "A")
        with pair("reserve", "B") as cams:
            self.assertEqual(tuple(cams), tuple(geo.identifiers("reserve", "B")))
            with self.assertRaises(ValueError):
                build("primary", "A")
            self.assertTrue(self.cam.project(0, 0).valid)
        self.assertEqual(geo.sp.ktotal("ALL"), 0)

    def test_broadcast(self):
        c = self.cam
        a = c.project(0., 0., 0.)
        self.assertEqual(a.valid.shape, ())
        self.assertEqual(a.sample.dtype, np.float64)
        self.assertEqual(a.valid.dtype, np.bool_)
        self.assertTrue(a.valid)
        self.assertEqual(c.project(np.empty((2, 0)), 0, 0).line.shape, (2, 0))
        with self.assertRaises(ValueError):
            c.project([1, 2], [1, 2, 3], 0)
        e = np.array([110.1, -11.9, 42.7], np.float32)[::-1]
        n = np.array([[-1900.1], [805.7]], np.float32)
        h = np.array([-.12345, -1012.143], np.float32)[:, None, None]
        low = c.project(e, n, h)
        self.assertEqual(low.line.shape, (2, 2, 3))
        for x, y in zip(low, c.project(e.astype(float), n.astype(float), h.astype(float))):
            np.testing.assert_array_equal(x, y)

    def test_chunk_crossing(self):
        c = self.cam
        e, n, h = np.array([-64., 0., 64., np.nan]), 64., np.linspace(-950., 950., 4107)[:, None]
        full = c.project(e, n, h, min_margin=64.)
        left, right = [c.project(e, n, block, min_margin=64.) for block in np.split(h, [4053])]
        for a, b, d in zip(full, left, right):
            np.testing.assert_allclose(a, np.vstack([b, d]), rtol=0, atol=1e-8, equal_nan=True)

    def test_invalid(self):
        c = self.cam
        x = c.project([np.nan, 250.001, 0, 0, 0], [0, 0, -2100.1, 0, 0],
                      [0, 0, 0, 11000.01, np.inf])
        self.assertFalse(x.valid.any())
        self.assertTrue(np.isnan(x[:3]).all())
        for m in [-1., np.inf, np.nan]:
            with self.assertRaises(ValueError):
                c.project(0., 0., min_margin=m)
        self.assertFalse(c.project(0., 0., min_margin=3000).valid)
        self.assertTrue(np.isfinite(c.project(-250., 2100., 11000.).sample))
        off = c.project(0., 0., [-11000., 11000.])
        self.assertTrue(np.all(off.margin < 0.))
        self.assertFalse(off.valid.any())

    def test_critical_margins(self):
        with pair("primary", "A") as cams:
            cam = next(iter(cams.values()))
            inputs, hits = edges(cam.site, cam._exact)
            self.assertEqual(len(hits), 4)
            expected = []
            points = point(cam.site, *inputs.T)
            ref = np.array([geo.locate(cam._exact, p) for p in points])
            for pad in (0., 64.):
                ans = cam.project(*inputs.T, min_margin=pad)
                ok = np.array([cam._exact.inside(u, v) and m >= pad for u, v, m in ref])
                np.testing.assert_array_equal(ans.valid, ok)
                critical = abs(ref[:, 2]-pad) < .002
                self.assertTrue(critical.any())
                np.testing.assert_array_equal(np.stack(ans[:3], axis=1)[critical], ref[critical])
                expected.append(ok)
        for pad, ok in zip((0., 64.), expected):
            detached = cam.project(*inputs.T, min_margin=pad)
            self.assertFalse(np.any(detached.valid & ~ok))
            self.assertTrue(np.any(~detached.valid & ok))

    def test_rays(self):
        c = self.cam
        lo, hi = c.span
        r = rays(c, [lo-.5, hi-.5, lo, lo, lo, lo-1], [-.5, 0, c.nl-.5, 0, np.nan, 0])
        np.testing.assert_array_equal(r.valid, [True, False, False, True, False, False])
        self.assertTrue(np.isnan(r.origin[~r.valid]).all())
        self.assertEqual(rays(c, np.empty((0, 1)), [1, 2]).origin.shape, (0, 2, 3))
        self.assertFalse(intersect(c, lo, 0., 11001.)[1])
        uv = c.project(np.arange(-64., 65.), 1280., 123.)
        hit, ok = intersect(c, uv.sample, uv.line, 123.)
        self.assertTrue(ok.all())
        p = point(c.site, np.arange(-64., 65.), 1280., 123.)
        self.assertLess(np.linalg.norm(hit-p, axis=1).max(), .001)

    def test_exception_cleanup(self):
        with self.assertRaisesRegex(RuntimeError, "test"):
            with pair("reserve", "A"):
                raise RuntimeError("test")
        self.assertEqual(geo.sp.ktotal("ALL"), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
