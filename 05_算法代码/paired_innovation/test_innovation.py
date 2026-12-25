"""Analytic tests, independent from generated development scenes."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_innovation import refine, _nuisance


def ideal(n=97):
    y, x = np.indices((n, n), dtype=float)
    plane = 1_700_000.+.08*x-.04*y
    slopes = np.array([[-.36, 0.], [.21, 0.]])
    # h=h(y) and purely horizontal parallax make the inverse rays exact.
    true = 1.2*np.sin(2*np.pi*y/44.)
    data = np.array([.5+.15*np.sin(.41*(x-s*true/1.5))+.04*np.cos(.38*y)
                     for s in slopes[:, 0]])
    return data, plane, plane.copy(), plane.copy(), plane+2., plane-2., slopes


class Tests(unittest.TestCase):
    def test_sign_and_symmetry(self):
        data, plane, stereo, prior, gs, inv, s = ideal()
        y = np.indices(plane.shape)[0]
        truth = 1.2*np.sin(2*np.pi*y/44.)
        result = refine(data, plane, stereo, prior, gs, inv, s)
        diag = result["diagnostics"]
        self.assertEqual(diag["split"], "y")
        step = diag["limit_m"]
        self.assertTrue(np.any(step > 0) and np.any(step < 0))
        self.assertGreater(np.mean(step*truth), 0.)
        swap = refine(data, plane, stereo, prior, inv, gs, s)
        np.testing.assert_array_equal(result["p_gs"], swap["p_inverse"])
        np.testing.assert_array_equal(result["p_inverse"], swap["p_gs"])
        same = refine(data, plane, stereo, prior, prior, prior, s)
        np.testing.assert_array_equal(step, same["diagnostics"]["limit_m"])
        np.testing.assert_array_equal(same["p_gs"], prior)
        np.testing.assert_array_equal(same["p_inverse"], prior)
        self.assertTrue(((result["p_gs"] >= prior) & (result["p_gs"] <= gs)).all())
        self.assertTrue(((result["p_inverse"] <= prior) & (result["p_inverse"] >= inv)).all())

    def test_nulls(self):
        data, plane, stereo, prior, gs, inv, s = ideal()
        y = np.indices(plane.shape)[0]
        for images, slopes in ((np.ones_like(data), s),
                               (np.stack((np.sin(y), np.cos(.3*y))), s),
                               (data, np.zeros_like(s)), (np.full_like(data, np.nan), s)):
            out = refine(images, plane, stereo, prior, gs, inv, slopes)
            for key in ("p_gs", "p_inverse"):
                np.testing.assert_array_equal(out[key], prior)
            np.testing.assert_array_equal(out["diagnostics"]["limit_m"], 0.)

    def test_holes_and_camera_field(self):
        im, plane, stereo, prior, gs, inv, s = ideal()
        slopes = np.broadcast_to(s[:, None, None], (2, *prior.shape, 2)).copy()
        prior[40:50, 42:54] = np.nan
        inv[21:28, 23:37] = np.nan
        im[0, 60:68, 25:50] = np.nan
        slopes[:, 12:21, 30:40] = np.nan
        before = [a.copy() for a in (im, plane, stereo, prior, gs, inv, slopes)]
        result = refine(im, plane, stereo, prior, gs, inv, slopes)
        for key in ("p_gs", "p_inverse", "traditional"):
            self.assertEqual(result[key].dtype, np.float64)
            np.testing.assert_array_equal(np.isfinite(result[key]), np.isfinite(prior))
        np.testing.assert_array_equal(result["p_inverse"][21:28, 23:37], prior[21:28, 23:37])
        np.testing.assert_array_equal(result["p_gs"][60:68, 25:50], prior[60:68, 25:50])
        for a, b in zip(before, (im, plane, stereo, prior, gs, inv, slopes)):
            np.testing.assert_array_equal(a, b)

    def test_absolute_offset_plane_reproduction_and_axis_swap(self):
        im, plane, _, prior, gs, inv, s = ideal()
        y, x = np.indices(plane.shape)
        stereo = plane+.07*x-.018*y+.63
        res = refine(im, plane, stereo, prior, gs, inv, s)
        np.testing.assert_allclose(res["traditional"], stereo, atol=1.e-8, rtol=0.)
        transposed = refine(im.transpose(0, 2, 1), plane.T, stereo.T, prior.T, gs.T,
                            inv.T, s[:, ::-1])
        self.assertEqual(transposed["diagnostics"]["split"], "x")
        self.assertTrue(np.any(transposed["p_gs"] > prior.T))
        shifted = refine(im, plane+200., stereo+200., prior+200., gs+200., inv+200., s)
        np.testing.assert_allclose(shifted["p_gs"], res["p_gs"]+200., atol=1.e-8, rtol=0.)

    def test_global_nuisance_projection(self):
        y, x = np.mgrid[-1:1:67j, -1:1:71j]
        m, gx, gy = np.sin(8*x+y), np.cos(8*x+y), np.sin(x-11*y)
        nuisance = .04+.1*m+.12*y*gx-.08*y*y*gy+.07*x*m
        r, w = _nuisance(nuisance, m, gx, gy, x, y, np.ones_like(x, bool))
        self.assertLess(abs(r).max(), 1.e-6)
        self.assertTrue(np.all(w > 0.))

    def test_shapes(self):
        args = ideal(33)
        with self.assertRaises(ValueError):
            refine(*args, gsd_m=0.)
        with self.assertRaises(ValueError):
            refine(*args[:-1], args[-1][0])


if __name__ == "__main__":
    unittest.main()
