"""Geometry, support and end-to-end checks. Synthetic inputs only."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "curvature_oblique")]
from lunargs import curvature, curvature_oblique as ob
from analytic import simulate


class ObliqueTests(unittest.TestCase):
    def test_chart_projection_and_scale(self):
        x = np.arange(-8., 9.)
        z = np.sin(x/3)*5.
        for pair in ((0., 21.), (-32., -17.), (-13., 42.), (-65., 63.)):
            g = ob._Geometry.make(pair, np.array([0., .6]), np.array([.2, -.4]), 7.)
            q = x - g.shear*z
            a = g.c[:, None]*x - g.s[:, None]*z
            b = g.c[:, None]*q - g.b[:, None]*z
            np.testing.assert_allclose(a, b, atol=1.e-13)
            np.testing.assert_allclose((np.diff(a/g.c[:, None], axis=0)[0])**2,
                                       (2*g.tau*z)**2, atol=1.e-12)
            np.testing.assert_allclose(q+g.shear*z, x, atol=1.e-13)

    def test_affine_inverse_and_fold(self):
        q = np.arange(-15., 16.)
        z = .14*q + .7
        a = ob._physical_centers(z[None], 1.5)
        np.testing.assert_allclose(a[0], (.14*q+.7)/(1+.14*1.5), atol=1.e-12)
        fold = np.array([[0., 0., 3., -2., 0., 0.]])
        self.assertTrue(np.isnan(ob._physical_centers(fold, 1.)[0, 2]))

    def test_frozen_exact(self):
        pair = (-16., 16.)
        images, target = simulate(pair, .5, .4, shape=(20, 32), sigmas=(.65, .65),
                                  offsets=(0., 0.), gain=1.)
        control = curvature.fit_scene(images, pair, .5, steps=11)
        result = ob.fit_scene(images, pair, .5, steps=11)
        self.assertEqual(result["backend"], "compat")
        for key in control:
            np.testing.assert_array_equal(result[key], control[key])
        native = ob.fit_scene(images, pair, .5, steps=11, mode="native")
        self.assertEqual(native["backend"], "native")
        self.assertLess(np.nanmean(np.abs(native["height_m"]-target)), .2)

    def test_metric_plane_and_origin(self):
        for pair, base in [((-33., -12.), -4.5), ((0., 23.), 5.)]:
            images, target = simulate(pair, .8, base, sigmas=(.55, .85), ripple=False)
            options = dict(max_abs_m=8., steps=28, detector_sigma_px=(.55, .85),
                           offsets_px=(.35, -.45), noise_sd=.003)
            t = ob.fit_scene(images, pair, .8, origin_m=1000., **options)
            self.assertTrue(t["valid"].any())
            self.assertLess(np.nanmean(np.abs(t["height_m"]-1000-target)), .16)
            self.assertLess(abs(t["gains"][0]/t["gains"][1]-1.06), .04)
            self.assertTrue(np.isnan(t["height_m"][~t["valid"]]).all())
            self.assertFalse(np.any(t["valid_all_depth"] & ~t["valid"]))

    def test_view_swap_and_strips(self):
        pair = (-6., 26.)
        images, _ = simulate(pair, .65, .8, shape=(26, 43))
        opts = dict(max_abs_m=4., noise_sd=.003, steps=15)
        previous = torch.get_num_threads()
        a = ob.fit_scene(images, pair, .65, detector_sigma_px=(.55, .85),
                         offsets_px=(.35, -.45), chunk_rows=9, **opts)
        b = ob.fit_scene(images[::-1], pair[::-1], .65, detector_sigma_px=(.85, .55),
                         offsets_px=(-.45, .35), chunk_rows=9, **opts)
        c = ob.fit_scene(images, pair, .65, detector_sigma_px=(.55, .85),
                         offsets_px=(.35, -.45), chunk_rows=40, **opts)
        self.assertEqual(torch.get_num_threads(), previous)
        np.testing.assert_array_equal(a["valid"], b["valid"])
        np.testing.assert_allclose(a["mean_m"], b["mean_m"], atol=1.e-5)
        np.testing.assert_allclose(a["mean_m"], c["mean_m"], atol=1.e-5)
        np.testing.assert_allclose(a["fitted"], b["fitted"][::-1], atol=1.e-6)
        self.assertGreater(np.abs(a["mean_m"]-a["init_mean_m"]).max(), 1.e-4)

    def test_camera_autograd(self):
        pair = (5., 34.)
        geom = ob._Geometry.make(pair, np.array([.55, .85]), np.array([.35, -.45]), 6.)
        camera = ob._Camera(15, 23, geom, ob.ref._Options(detector_sigma_px=0.))
        rng = torch.Generator().manual_seed(72)
        gray = torch.rand((15, 23), generator=rng)
        z = torch.full((15, 23), .19, requires_grad=True)
        direction = torch.zeros_like(z)
        direction[7, 12] = 1.
        def value(z):
            return camera(z, gray)[0][1, 7, 11:14].sum()
        d = (torch.autograd.grad(value(z), z)[0]*direction).sum()
        with torch.no_grad():
            fd = (value(z+.003*direction)-value(z-.003*direction))/.006
        self.assertGreater(abs(d.item()), 1.e-4)
        self.assertAlmostEqual(d.item(), fd.item(), delta=1.5e-4)

    def test_invalid_and_unobservable(self):
        blank = np.ones((2, 24, 36), dtype=float)*.4
        for pair, opts in [((0, 0), {}), ((0, 90), {}), ((1, 1+1.e-9), {}),
                           ((0, 30), {"offsets_px": (100, 0)}),
                           ((1, 2), {"mode": "compat"}), ((1, 2), {"increment_m": 0}),
                           ((1, 2), {"device": "cuda"}), ((-64, 64), {"max_abs_m": 50})]:
            with self.assertRaises(ValueError):
                ob.fit_scene(blank, pair, .5, steps=0, **opts)
        with self.assertRaises(TypeError):
            ob.fit_scene(blank, (0, 26), .5, truth=object())
        result = ob.fit_scene(blank, (0, 26), .5, steps=0)
        self.assertFalse(result["valid"].any())
        self.assertTrue(np.isnan(result["height_m"]).all())


if __name__ == "__main__":
    unittest.main()
