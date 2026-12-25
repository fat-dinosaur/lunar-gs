"""Run with unittest discover -s 05_算法代码/tests -p 'test_splat*.py'."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lunargs import splat


class GeometryTests(unittest.TestCase):
    def test_sign_center_and_covariance(self):
        # x = 4 m, z = 2 m, gsd = 2 m, W = 6. Near-positive, in pitches.
        u, d, var = splat._project(2., 1., 30., 2.5)
        self.assertAlmostEqual(u, 2.5 + math.sqrt(3) - 0.5)
        self.assertAlmostEqual(d, 1 + math.sqrt(3) / 2)
        opt = splat._DEFAULTS
        self.assertAlmostEqual(var, 0.75 * opt.sigma_xy_px**2 + 0.25 * opt.sigma_z_px**2)
        u2, d2, _ = splat._project(-2., 1., -30., 2.5)
        self.assertAlmostEqual(u2, 5 - u)
        self.assertAlmostEqual(d2, d)

    def test_two_layers_and_background(self):
        # Project 02 example: camera at z=20 m, distances 10 and 17 m.
        weights = splat._weights(torch.tensor([[0.40, 0.50]]))
        torch.testing.assert_close(weights, torch.tensor([[0.40, 0.30]]))
        stats = splat._statistics(weights, torch.tensor([[10., 3.]]))
        self.assertAlmostEqual(stats["opacity"].item(), 0.70, places=6)
        self.assertAlmostEqual(20 - stats["mean_m"].item(), 13., places=5)
        self.assertEqual(20 - stats["median_m"].item(), 10.)
        self.assertEqual(stats["mode_m"].item(), 10.)
        self.assertAlmostEqual(stats["spread_m"].item(), math.sqrt(12), places=5)

    def test_median_mode_ties_and_empty(self):
        w = torch.tensor([[.4, .3, .25], [.25, .25, 0.], [0., 0., 0.]])
        s = splat._statistics(w, torch.tensor([[4., 1., -2.]]).expand_as(w))
        self.assertEqual(s["median_m"][:2].tolist(), [1., 4.])
        self.assertEqual(s["mode_m"][:2].tolist(), [4., 4.])
        self.assertEqual(s["opacity"][-1].item(), 0.)
        for key in ("mean_m", "mode_m", "median_m", "spread_m"):
            self.assertTrue(torch.isnan(s[key][-1]))

    def test_tile_boundaries_overlaps_ties_and_empty(self):
        # Shared boundary columns, an off-screen point and an empty tile.
        u = torch.tensor([[5.5, 1.5, 4., -2.5, 50., 2.]])
        d = torch.tensor([[1., 1., 2., 0., -4., 3.]])
        columns = torch.arange(16, dtype=torch.float32).view(-1, 4)
        index, valid = splat._tile_members(u, d, columns)
        self.assertEqual(index[0, 0][valid[0, 0]].tolist(), [5, 2, 0, 1, 3])
        self.assertEqual(index[0, 1][valid[0, 1]].tolist(), [5, 2, 0, 1])
        self.assertFalse(valid[0, -1].any())

    def test_strip_render_against_scalar_compositor(self):
        # Independent brute force. Vary gray and height by row and column.
        # Several centers swap depth order between the two oblique views.
        h, w = 5, 9  # Includes a partially filled last tile.
        iy, ix = np.indices((h, w))
        z = 0.9 * np.cos(1.7 * ix + 0.6 * iy)
        gray = 0.1 + 0.8 * (ix + 2 * iy) / (w + 2 * h - 3)
        peak = 0.35 + 0.1 * ((ix + iy) % 5)
        params = (torch.tensor(z), torch.logit(torch.tensor(gray)),
                  torch.logit(torch.tensor(peak / 0.995)))
        cx, cy = (w - 1) / 2, (h - 1) / 2
        for angle in (0., -37., 37.):
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            opt = splat._DEFAULTS
            var = (opt.sigma_xy_px * c)**2 + (opt.sigma_z_px * s)**2
            order = sorted(np.ndindex(h, w),
                           key=lambda p: -(ix[p] - cx) * s - z[p] * c)
            expected = np.zeros((h, w))
            for v, u in np.ndindex(h, w):
                t = 1.
                for p in order:
                    dx = u - ((ix[p] - cx) * c - z[p] * s + cx)
                    dy = v - ((iy[p] - cy) + cy)
                    if max(abs(dx), abs(dy)) <= splat._RADIUS + 0.5:
                        q = dx**2 / var + (dy / opt.sigma_xy_px)**2
                        alpha = peak[p] * math.exp(-0.5 * q)
                        expected[v, u] += t * alpha * gray[p]
                        t *= 1 - alpha
                expected[v, u] += t * 0.23
            actual = torch.cat([splat._render(params, strip, angle, 0.23)
                                for strip in splat._strips(h, w, 2, "cpu")])
            np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6, rtol=0)

    def test_finite_difference_away_from_order_changes(self):
        gen = torch.Generator().manual_seed(5)
        params = [torch.randn(4, 6, dtype=torch.float64, generator=gen, requires_grad=True)
                  for _ in range(3)]
        strip = next(splat._strips(4, 6, 4, "cpu"))

        def pixel():
            return splat._render(params, strip, -28., 0.12)[2, 3]

        pixel().backward()
        with torch.no_grad():
            for p in params:
                j = int(p.grad.abs().argmax())
                self.assertGreater(p.grad.flatten()[j].abs().item(), 1e-5)
                eps = 1e-6
                p.flatten()[j] += eps
                high = pixel()
                p.flatten()[j] -= 2 * eps
                low = pixel()
                p.flatten()[j] += eps
                self.assertAlmostEqual(((high - low) / (2 * eps)).item(),
                                       p.grad.flatten()[j].item(), places=7)


class FitTests(unittest.TestCase):
    @staticmethod
    def data():
        # Constant positive z = 1.5 pitches, with a smooth fixed texture.
        y, u = np.mgrid[:10, :16]
        a = np.deg2rad([-30., 0., 30.])[:, None, None]
        x = (u - 7.5 + 1.5 * np.sin(a)) / np.cos(a)
        gray = 0.45 + 0.29 * np.sin(x * 0.91 + y * 0.24)
        return np.where(np.abs(x) < 8, gray, 0.).astype(np.float32), [-30, 0, 30]

    def test_training_and_contract(self):
        images, angles = self.data()
        original = images.copy()
        state = torch.random.get_rng_state()
        before = splat.fit_scene(images, angles, 2., steps=0)
        after = splat.fit_scene(images, angles, 2., steps=35)
        np.testing.assert_array_equal(original, images)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        self.assertEqual(set(after), {"mean_m", "median_m", "mode_m", "opacity",
                                      "spread_m", "fitted"})
        for key, value in after.items():
            self.assertEqual(value.shape, images.shape if key == "fitted" else images.shape[1:])
            self.assertEqual(value.dtype, np.float32)
            self.assertTrue(np.isfinite(value).all())
        self.assertTrue(((after["opacity"] >= 0.) & (after["opacity"] <= 1.000001)).all())
        self.assertTrue((after["spread_m"] >= 0).all())
        self.assertLess(np.mean((after["fitted"] - images)**2),
                        0.5 * np.mean((before["fitted"] - images)**2))
        self.assertGreater(after["mean_m"][2:-2, 3:-3].mean(), 0.5)

    def test_chunking_seed_and_metric_scale(self):
        images, angles = self.data()
        a = splat.fit_scene(images, angles, 1., steps=4, seed=71, chunk_rows=3)
        b = splat.fit_scene(images, angles, 2., steps=4, seed=71, chunk_rows=10)
        repeat = splat.fit_scene(images, angles, 1., steps=4, seed=71, chunk_rows=3)
        for key in a:
            np.testing.assert_array_equal(a[key], repeat[key])
            scale = 2. if key.endswith("_m") else 1.
            np.testing.assert_allclose(scale * a[key], b[key], rtol=1e-5, atol=1e-5)

    def test_invalid_input_and_unexpected_keywords(self):
        images, angles = self.data()
        for data, views, pitch in [(images[0], angles, 1.), (images, angles, 0.),
                                   (images, [0, 1], 1.), (images, [0, 0, 0], 1.),
                                   (images, [0, 90, -1], 1.), (images * np.nan, angles, 1.),
                                   (images.astype(np.uint8), angles, 1.), (images + 1, angles, 1.)]:
            with self.assertRaises(ValueError):
                splat.fit_scene(data, views, pitch, steps=0)
        with self.assertRaises(TypeError):
            splat.fit_scene(images, angles, 1., steps=0, terrain=object())
        with self.assertRaises(ValueError):
            splat.fit_scene(images, angles, 1., steps=0, chunk_rows=0)

    def test_transparent_scene_without_nadir_observation(self):
        images, angles = self.data()
        result = splat.fit_scene(images[::2], angles[::2], 1., steps=0,
                                 init_opacity_logit=-40., background=0.25)
        self.assertTrue((result["opacity"] < 1e-6).all())
        np.testing.assert_allclose(result["fitted"], 0.25)
        for key in ("mean_m", "median_m", "mode_m", "spread_m"):
            self.assertTrue(np.isnan(result[key]).all())
