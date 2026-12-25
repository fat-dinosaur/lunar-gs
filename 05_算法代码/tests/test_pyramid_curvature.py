"""No terrain module, landmark, synthetic pit or reference map is used."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lunargs import curvature as cv
from lunargs import pyramid


def sheets():
    y, u = np.mgrid[:15, :23]
    angles = [-17., 17.]
    a = np.deg2rad(angles)[:, None, None]
    frames = []
    for z in (-1., .8, 0.):
        x = (u - 11 + z * np.sin(a)) / np.cos(a)
        frames.append(.41 + .18*np.cos(.8*x + .2*y) + .10*np.sin(x))
    return np.stack(frames), angles


class AnalysisTests(unittest.TestCase):
    def test_free_affine_null_and_saddle(self):
        r, c = np.mgrid[:11, :13]
        z = torch.tensor(3 + .5*c - .25*r)[None].requires_grad_()
        w = torch.linspace(.05, 1., z.numel()).reshape_as(z)
        self.assertGreater(float(cv._prior(z.detach(), w, 1)), 0.)
        energy = cv._prior(z, w, 2)
        self.assertEqual(energy.item(), 0.)
        self.assertEqual(torch.autograd.grad(energy, z)[0].abs().max().item(), 0.)
        # Pure second derivatives alone would miss x*y.
        self.assertEqual(cv._prior(torch.tensor(r*c)[None], torch.ones_like(z), 2).item(), 120.)

    def test_transfer_against_actual_stencils(self):
        # Plane waves checked *inside* the free boundary. Mixed derivative
        # amplitude and its factor two are tested on oblique waves too.
        y, x = np.mgrid[:34, :32]
        for f in ((0., 0.), (1/32, 0.), (1/8, 1/17), (0., .5)):
            obs = torch.tensor(np.cos(2*np.pi*(f[0]*x + f[1]*y)))[None]
            for order, strength in ((1, 16.), (2, 256.)):
                gain = cv.transfer(f, 1., strength, order)
                z = (gain*obs).requires_grad_()
                energy = .5*(z-obs).square().sum() + strength*cv._prior(z, torch.ones_like(z), order)
                grad = torch.autograd.grad(energy, z)[0]
                self.assertLess(grad[:, 2:-2, 2:-2].abs().max().item(), 1.e-10)
        f = [[1/64, 0], [1/4, 0]]
        a, b = cv.transfer(f, 1., 16., 1), cv.transfer(f, 1., 256., 2)
        self.assertGreater(b[0], a[0])
        self.assertLess(b[1], a[1])

    def test_information_and_balance(self):
        images, angles = sheets()
        flat = np.full_like(images[0], .3)
        flat[1] *= 1.08
        target, info, weight, _ = cv._guidance(flat, angles, .015, True)
        np.testing.assert_allclose(target[0], target[1])
        self.assertEqual(info.max(), 0)
        self.assertEqual(weight.min(), 1)
        weak = cv._guidance(images[0], [-4., 4.], .015, True)[1]
        self.assertGreater(cv._guidance(images[0], angles, .015, True)[1].mean(), weak.mean())

class FitTests(unittest.TestCase):
    def test_reference_initialization(self):
        im, angles = sheets()
        baseline = pyramid.fit_scene(im[0], angles, .5, steps=0, seed=11)
        init = cv.fit_scene(im[0], angles, .5, steps=0)
        np.testing.assert_array_equal(init["init_m"], baseline["init_m"])
        np.testing.assert_allclose(init["mean_m"], baseline["init_mean_m"], atol=1.e-6)
        fit = cv.fit_scene(im[0], angles, .5, steps=12)
        self.assertGreater(np.abs(fit["centers_m"]-init["init_m"]).max(), 1.e-4)
        self.assertLess(np.linalg.norm(fit["fitted"]-im[0]), np.linalg.norm(init["fitted"]-im[0]))
        self.assertLess(fit["mean_m"][4:-4, 5:-5].mean(), -.25)

    def test_rejects_leaks_and_invalid_inputs(self):
        im, angles = sheets()
        with self.assertRaises(TypeError):
            cv.fit_scene(im[0], angles, .5, truth=object())
        for opts in (dict(order=0), dict(steps=-1), dict(max_batch=0), dict(strength=np.nan)):
            with self.assertRaises(ValueError):
                cv.fit_scene_batch(im, angles, .5, device="cpu", **opts)
        for pair in ([1, 1], [1, 2], [0, 0], [90, -90]):
            with self.assertRaises(ValueError):
                cv.fit_scene(im[0], pair, .5)
        with self.assertRaises(ValueError):
            cv.fit_scene(im[0] * np.nan, angles, .5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA runtime required")
    def test_graph_and_scene_independence(self):
        images, angles = sheets()
        kw = dict(steps=17, chunk_rows=7)
        a = cv.fit_scene_batch(images, angles, .5, **kw)
        b = cv.fit_scene_batch(images, angles, .5, **kw)
        c = cv.fit_scene_batch(images[::-1], angles, .5, max_batch=2, **kw)
        d = cv.fit_scene(images[1], angles, .5, **kw)
        for key in a:
            self.assertTrue(np.isfinite(a[key]).all())
            np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_allclose(a[key], c[key][::-1], atol=2.e-6, rtol=1.e-5)
            np.testing.assert_allclose(a[key][1], d[key], atol=2.e-5, rtol=1.e-4)


if __name__ == "__main__":
    unittest.main()
