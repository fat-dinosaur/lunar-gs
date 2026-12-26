"""Synthetic checks, with no project data. CUDA tests skip on CPU-only PyTorch."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lunargs import pyramid as ref
from lunargs import pyramid_batch as batch


def sheets():
    y, u = np.mgrid[:13, :23]
    angles = [-18., 7., 21.]
    a = np.deg2rad(angles)[:, None, None]
    frames = []
    for z in (-1.2, 0.8, 0.):
        x = (u - 11 + z * np.sin(a)) / np.cos(a)
        frames.append(0.41 + 0.18 * np.cos(0.8 * x + 0.2 * y) + 0.10 * np.sin(x))
    return np.stack(frames), angles


class InterfaceTests(unittest.TestCase):
    def test_cpu_reference_and_seed_vector(self):
        images, angles = sheets()
        out = batch.fit_scene_batch(images, angles, 0.5, steps=2, seed=[11, 41, 73], device="cpu")
        for i, seed in enumerate((11, 41, 73)):
            scalar = ref.fit_scene(images[i], angles, 0.5, steps=2, seed=seed)
            self.assertEqual(set(out), set(scalar))
            for k in scalar:
                np.testing.assert_array_equal(scalar[k], out[k][i])

    def test_validation(self):
        images, angles = sheets()
        for data, a in ((images[0], angles), (images[:0], angles), (images, [0, 0, 0]),
                        (images * np.nan, angles), (images, angles[:2])):
            with self.assertRaises(ValueError):
                batch.fit_scene_batch(data, a, 1., device="cpu")
        for kw in ({"seed": [1, 2]}, {"seed": 1.2}, {"max_batch": 0}, {"steps": -1}):
            with self.assertRaises(ValueError):
                batch.fit_scene_batch(images, angles, 1., device="cpu", **kw)
        with self.assertRaises(TypeError):
            batch.fit_scene_batch(images, angles, 1., device="cpu", truth=object())

    def test_scatter_and_adjoint(self):
        # Include a height just above a half-layer boundary, extreme shifts,
        # a non-square crop and both signs of tilt.
        angles = [-36., 0., 22.]
        options = ref._Options()
        g = torch.Generator().manual_seed(3)
        z = torch.rand((2, 9, 17), generator=g) * 12 - 6
        z[0].clamp_(max=0.5)
        z[0, 2, 7] = torch.nextafter(torch.tensor(0.5), torch.tensor(1.))
        gray = torch.rand(z.shape, generator=g)
        z.requires_grad_()
        gray.requires_grad_()
        scalar = ref._Splat(9, 17, angles, options)
        combined = batch._Renderer(9, 17, angles, options, 6., "cpu")
        out, opacity = combined(z, gray)
        expected, expected_a = (torch.stack(v) for v in zip(*[scalar(*s) for s in zip(z, gray)]))
        torch.testing.assert_close(out, expected, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(opacity, expected_a, atol=2e-6, rtol=1e-5)
        for a, b in zip(torch.autograd.grad(out.square().sum(), (z, gray)),
                        torch.autograd.grad(expected.square().sum(), (z, gray))):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA runtime required")
class CudaTests(unittest.TestCase):
    def test_graph_repeat_order_and_split(self):
        images, angles = sheets()
        state = torch.random.get_rng_state()
        opts = dict(steps=23, chunk_rows=6, noise_sd=0.)
        a = batch.fit_scene_batch(images, angles, 0.5, seed=[11, 41, 73], **opts)
        b = batch.fit_scene_batch(images, angles, 0.5, seed=[11, 41, 73], **opts)
        c = batch.fit_scene_batch(images[::-1], angles, 0.5, seed=[73, 41, 11],
                                  max_batch=2, **opts)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        for k in a:
            self.assertTrue(np.isfinite(a[k]).all())
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_allclose(a[k], c[k][::-1], atol=1e-6, rtol=1e-6)
        for i, expected in enumerate((-0.6, 0.4, 0.)):
            self.assertAlmostEqual(float(a["init_m"][i, :, 5:-5].mean()), expected, delta=0.06)
        self.assertGreater(np.abs(a["centers_m"] - a["init_m"]).max(), 1e-3)

    def test_frozen_and_eager(self):
        images, angles = sheets()
        for n in (0, 3, 16):
            out = batch.fit_scene(images, angles, 0.5, steps=n, refine_geometry=False)
            np.testing.assert_array_equal(out["centers_m"], out["init_m"])
            np.testing.assert_array_equal(out["mean_m"], out["init_mean_m"])
            expected = ref.fit_scene(images[1], angles, 0.5, steps=n, refine_geometry=False)
            for key in out:
                np.testing.assert_allclose(out[key][1], expected[key], atol=2e-5, rtol=1e-5)
