"""Self-contained checks. No experiment data or shared files."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lunargs import pyramid as p


class RenderingTests(unittest.TestCase):
    def test_projection_sign_and_layer_compositing(self):
        # Put a bright point on a constant-height sheet: positive z moves
        # left for positive camera tilt. Inspect the deposited energy directly.
        render = p._Splat(7, 9, [-30., 30.], p._Options(detector_sigma_px=0))
        z = torch.full((7, 9), 2.)
        value = torch.zeros_like(z)
        value[2, 4] = 1
        _, moment = render._mass(z, value)
        energy = moment.sum(1)
        self.assertEqual([int(im.argmax()) for im in energy], [2 * 9 + 5, 2 * 9 + 3])

        # At nadir all points lie on layer centers. A single near, white
        # point competes with black points in the layer behind it.
        render = p._Splat(7, 9, [0.], p._Options(detector_sigma_px=0))
        z.fill_(-0.5)
        z[2, 4] = 0.5
        image, opacity = render(z, value)
        total = sum(math.exp(-2 * i**2) for i in range(-2, 3))
        near = 1 / total
        self.assertAlmostEqual(float(opacity[0, 2, 4]), 1 - math.exp(-total), places=6)
        self.assertAlmostEqual(float(image[0, 2, 4]),
                               (1 - math.exp(-near)) / (1 - math.exp(-total)), places=6)
        behind, _ = render(-z, value)
        self.assertAlmostEqual(float(behind[0, 2, 4]),
                               float(image[0, 2, 4]) * math.exp(near - total), places=6)

    def test_derivatives_within_footprint_and_layer(self):
        render = p._Splat(6, 10, [-17., 17.], p._Options())
        render.c, render.s = render.c.double(), render.s.double()
        render.vertical, render.psf = render.vertical.double(), render.psf.double()
        generator = torch.Generator().manual_seed(5)
        z = torch.rand((6, 10), generator=generator, dtype=torch.float64) * 0.6 - 0.3
        color = torch.rand(z.shape, generator=generator, dtype=z.dtype)
        z.requires_grad_()
        color.requires_grad_()

        def probe():
            return render(z, color)[0][0, 2, 4]

        probe().backward()
        with torch.no_grad():
            for param in (z, color):
                i = int(param.grad.abs().argmax())
                gradient = param.grad.flatten()[i].item()
                self.assertGreater(abs(gradient), 1e-5)
                param.flatten()[i] += 1e-5
                high = probe()
                param.flatten()[i] -= 2e-5
                low = probe()
                param.flatten()[i] += 1e-5
                self.assertAlmostEqual(float((high - low) / 2e-5), gradient, places=6)

    def test_full_vs_striped_psf_and_gradients(self):
        g = torch.Generator().manual_seed(7)
        z = torch.randn((15, 18), generator=g, requires_grad=True)
        radiance = torch.rand(z.shape, generator=g, requires_grad=True)
        render = p._Splat(*z.shape, [-15., 10.], p._Options(chunk_rows=3))
        whole = render(z, radiance)[0]
        pieces = torch.cat([render(z[src], radiance[src])[0][:, crop]
                            for _, src, crop in render.strips()], dim=1)
        torch.testing.assert_close(whole, pieces, rtol=1e-5, atol=1e-6)
        for a, b in zip(torch.autograd.grad(whole.sum(), (z, radiance)),
                        torch.autograd.grad(pieces.sum(), (z, radiance))):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-6)



class FitTests(unittest.TestCase):
    @staticmethod
    def observations(height):
        # A textured, offset surface defined beyond the output patch.
        y, u = np.mgrid[0:13, 0:24]
        angles = [-23., 0., 23.]
        a = np.deg2rad(angles)[:, None, None]
        x = (u - 11.5 + height * np.sin(a)) / np.cos(a)
        images = 0.45 + 0.16 * np.sin(x * 0.75 + y * 0.2) + 0.10 * np.cos(x * 1.08)
        return images, angles

    def test_signed_scan_noiseless_and_units(self):
        for sign in (-1, 1):
            images, angles = self.observations(sign * 1.2)
            out = p.fit_scene(images, angles, 0.5, steps=0, noise_sd=0)
            self.assertAlmostEqual(float(out["init_m"][:, 5:-5].mean()), sign * 0.6, delta=0.06)
            self.assertAlmostEqual(float(out["mean_m"][:, 5:-5].mean()), sign * 0.6, delta=0.06)
            self.assertEqual(out["fitted"].shape, images.shape)
            for key, value in out.items():
                self.assertEqual(value.dtype, np.float32)
                self.assertTrue(np.isfinite(value).all())
                if key != "fitted":
                    self.assertEqual(value.shape, images.shape[1:])

    def test_optimization_and_ablation(self):
        images, angles = self.observations(0.9)
        copy = images.copy()
        state = torch.random.get_rng_state()
        args = dict(gsd_m=0.5, seed=11, chunk_rows=6)
        before = p.fit_scene(images, angles, steps=0, **args)
        frozen = p.fit_scene(images, angles, steps=20, refine_geometry=False, **args)
        full = p.fit_scene(images, angles, steps=20, **args)
        np.testing.assert_array_equal(images, copy)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        np.testing.assert_array_equal(frozen["init_m"], frozen["centers_m"])
        np.testing.assert_array_equal(frozen["mean_m"], full["init_mean_m"])
        np.testing.assert_array_equal(before["init_m"], full["init_m"])
        self.assertGreater(np.abs(full["centers_m"] - full["init_m"]).max(), 1e-3)
        for out in (frozen, full):
            self.assertLess(np.mean((out["fitted"] - images)[:, :, 5:-5]**2),
                            np.mean((before["fitted"] - images)[:, :, 5:-5]**2))
        self.assertTrue(((full["opacity"] > 0.) & (full["opacity"] <= 1.)).all())

    def test_repeat_and_scale_equivariance(self):
        data, angles = self.observations(-1.25)
        a = p.fit_scene(data, angles, 0.5, seed=23, steps=7)
        b = p.fit_scene(data, angles, 1., seed=23, steps=7, max_abs_m=6., increment_m=0.2)
        c = p.fit_scene(torch.tensor(data), angles, 0.5, seed=23, steps=7)
        for k in a:
            np.testing.assert_array_equal(a[k], c[k])
            np.testing.assert_allclose(a[k] * (2 if k.endswith("_m") else 1), b[k],
                                       atol=1e-6, rtol=1e-6)

    def test_invalid_input(self):
        data, angles = self.observations(0.)
        for kw in ({"steps": -1}, {"window": 0}, {"layer_px": 0}, {"chunk_rows": 0},
                   {"noise_sd": -1.}, {"device": "cuda"}, {"levels": (4, 0)}):
            with self.assertRaises(ValueError):
                p.fit_scene(data, angles, 1., **kw)
        with self.assertRaises(TypeError):
            p.fit_scene(data, angles, 1., steps=0, reference=object())
        for bad, a, gsd in ((data * np.nan, angles, 1.), (data, [1, 1, 1], 1.),
                            (data, angles, 0.), (data.astype(np.uint8), angles, 1.)):
            with self.assertRaises(ValueError):
                p.fit_scene(bad, a, gsd, steps=0)
