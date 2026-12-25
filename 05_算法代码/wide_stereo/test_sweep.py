"""Synthetic unit checks. Independent affine stub, no lunar pixel or laser read."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from strips import Strip, artificial
from sweep import correlation, cube, peaks, quad, search


class Plane:
    def __init__(self, matrix, slopes):
        self.grid = self
        self.m = np.asarray(matrix)
        self.slopes = np.asarray(slopes)

    def radial(self, e, s):
        return np.asarray(e), np.asarray(s)

    def project(self, r, z):
        e = r[0]+self.slopes[0]*z
        s = r[1]+self.slopes[1]*z
        return self.m[0, 0]*e+self.m[0, 1]*s+2532., self.m[1, 0]*e+self.m[1, 1]*s+200.

    def direct(self, e, s, z):
        return self.project(self.radial(e, s), z)

    def render(self, texture, height, bias, gain):
        # Inverse affine image formation in independent native columns/rows.
        y, x = np.ogrid[-200.:200., -2532.:2532.]
        m = np.linalg.inv(self.m)
        e = m[0, 0]*x+m[0, 1]*(y-bias)-self.slopes[0]*height
        s = m[1, 0]*x+m[1, 1]*(y-bias)-self.slopes[1]*height
        im = map_coordinates(texture, [(s+520)/2., (e+6000)/2.], order=1,
                             mode="constant", cval=np.nan)
        return Strip(im.astype(np.float32)*gain+.05, 0)


def planes():
    return (Plane([[.534, -.002], [.005, -.616]], [-.344, -.002]),
            Plane([[.586, .04], [.044, -.616]], [.163, .010]))


def synthetic(height=1236.75, bias=-9.6):
    tex = np.random.default_rng(6732).standard_normal((520, 6000), dtype=np.float32)
    tx = gaussian_filter(tex, 1.4)
    v, w = planes()
    return (v, w), (v.render(tx, height, 0., 1.), w.render(tx, height, bias, 1.5))


class TestStereo(unittest.TestCase):
    def test_select(self):
        h = np.array([-4., 0., 4., 118., 130.])
        b = np.arange(3)
        a = np.zeros((5, 3))
        a[:, 0] = [0., 1., .95, .2, .4]
        p = peaks(a, h, b)
        self.assertEqual([x.height_m for x in p], [0., 130.])
        self.assertAlmostEqual(quad([0., 1., .5], 1, 3.), .5)

    def test_correlations(self):
        a = np.linspace(-1., 1., 16).reshape((1, 4, 4))
        b = np.concatenate([a*2+.5, -a, np.ones_like(a)])
        c = correlation(a, b)
        np.testing.assert_allclose(c[:2], [1., -1.])
        self.assertEqual(c[2], -np.inf)

    def test_numerical_sign(self):
        rays, strips = synthetic()
        h, b = np.array([1200., 1236.75, 1260.]), np.array([-9.6, 0., 9.6])
        c = cube(rays, strips, h, b, pitch=2., half=16)
        self.assertGreater(c[1, 0], .995)
        self.assertEqual(np.unravel_index(np.argmax(c), c.shape), (1, 0))
        r = search(rays, strips)
        self.assertEqual(r["status"], "ok")
        p = r["refined"][0]
        self.assertAlmostEqual(p["height_m"], 1236.75, delta=.65)
        self.assertAlmostEqual(p["bias_px"], -9.6, delta=.15)

    def test_no_implicit_overlap(self):
        st = Strip(np.ones((55, 55)), 0)
        self.assertFalse(np.isfinite(st.filtered(2.).sample((np.array([.2]), np.array([.1])))[0]))
        self.assertTrue(np.isfinite(st.filtered(2.).sample((np.array([9.]), np.array([9.])))[0]))
        a = cube(planes(), [st, st], [0., 10.], [0., 1.], pitch=2., half=3)
        self.assertFalse(np.isfinite(a).any())

    def test_separation(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                artificial(Path(d)/"truth.npz")
            np.savez(Path(d)/"image.npz", height_m=np.ones(2))
            with self.assertRaises(ValueError):
                artificial(Path(d)/"image.npz")


if __name__ == "__main__":
    unittest.main(verbosity=2)
