"""Analytic CPU tests, no observations or experiment scores read."""
import unittest
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relief_update import refine
from relief_update.relief_update import _Splat, _bend


def plates(n=32, z_m=1.):
    """Continuous shared texture independently sampled on a translated plane."""
    y, x = np.mgrid[:n, :n]
    vectors = np.array([[-.37, -.12], [.18, .16]])
    frames = []
    for se, ss in vectors:
        u, v = x - se*z_m/2, y - ss*z_m/2
        frames.append(.5+.11*np.sin(.8*u+.13*v)+.08*np.sin(.28*u-.75*v)+.06*np.cos(.47*v))
    return np.stack(frames), vectors


class Forward(unittest.TestCase):
    def test_projection_sign_and_fractional_units(self):
        keep = torch.ones(12, 12, dtype=torch.bool)
        slopes = torch.tensor([[-.3365, -.0024], [.161, .0111]])
        model = _Splat(slopes, keep, .60)
        z = torch.full((12, 12), 5./2)
        pixel = model.project(z)[:, 5*12+7]
        torch.testing.assert_close(pixel, torch.tensor([7., 5.])+slopes*2.5)
        idx, w = model.footprint(z)
        torch.testing.assert_close(w[:, 5*12+7].sum(-1), torch.ones(2))
        self.assertTrue((idx >= 0).all() and (idx < 144).all())

    def test_coverage_and_front_to_back(self):
        keep = torch.zeros(16, 16, dtype=torch.bool)
        keep[8, 7] = keep[8, 9] = True
        model = _Splat(torch.tensor([[.5, 0.], [0., 0.]]), keep, .60)
        z = torch.zeros(16, 16)
        z[8, 7], z[8, 9] = 2., -2.
        gray = torch.zeros_like(z)
        gray[8, 7] = 1.
        seen = torch.ones(2, 16, 16, dtype=torch.bool)
        pred, alpha, mass, coverage, visibility = model.render(z, gray, seen)
        self.assertGreater(pred[0, 8, 8].item(), .5)
        self.assertGreater(visibility[0, 8, 7].item(), visibility[0, 8, 9].item())
        torch.testing.assert_close(mass.sum((1, 2)), torch.full((2,), 2.))
        torch.testing.assert_close(alpha, -torch.expm1(-mass))
        torch.testing.assert_close(coverage[:, 8, 7], torch.ones(2))
        torch.testing.assert_close(visibility.sum((1, 2)), alpha.sum((1, 2)))

    def test_jacobian_and_curvature(self):
        n = 16
        images, slopes = plates(n)
        model = _Splat(torch.tensor(slopes).double(), torch.ones(n, n, dtype=torch.bool), .6)
        gray = torch.tensor(images[0])
        z = torch.full_like(gray, .34, requires_grad=True)
        def measure(h):
            pred = model.render(h, gray)[0]
            return pred[0, 8, 8]+.7*pred[1, 8, 8]
        d = torch.autograd.grad(measure(z), z)[0][8, 8].item()
        e = torch.zeros_like(z)
        e[8, 8] = 1.e-4
        fd = ((measure(z+e)-measure(z-e))/2.e-4).item()
        self.assertGreater(abs(d), 1.e-5)
        self.assertAlmostEqual(d, fd, delta=1.e-7)
        y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        keep = torch.ones_like(x, dtype=torch.bool)
        self.assertEqual(_bend(.25*x+.5*y, keep).item(), 0.)
        self.assertEqual(_bend(x*y, keep).item(), (n-1)**2)

class Contract(unittest.TestCase):
    def test_initial_and_missing(self):
        pair, slopes = plates()
        pair[:, 8:12, 9:13] = np.nan
        init = np.full((32, 32), .37)
        init[18, 17] = np.nan
        orig = init.copy()
        result = refine(pair, init, slopes, steps=0)
        np.testing.assert_array_equal(init, result["init_m"])
        np.testing.assert_array_equal(init, result["residual_m"])
        self.assertFalse(result["valid"][18, 17])
        self.assertFalse(result["valid"][10, 11])
        with torch.inference_mode():
            result = refine(pair, init, slopes, steps=6)
        np.testing.assert_array_equal(init, orig)
        mask = ~result["valid"]
        np.testing.assert_array_equal(init[mask], result["residual_m"][mask])
        self.assertTrue(np.isfinite(result["residual_m"][~mask]).all())

    def test_plane_direction_and_swap(self):
        pair, slopes = plates()
        init = np.zeros((32, 32))
        state = torch.get_num_threads()
        a = refine(pair, init, slopes)
        b = refine(pair[::-1], init, slopes[::-1])
        self.assertEqual(state, torch.get_num_threads())
        center = a["residual_m"][6:-6, 6:-6]
        self.assertLess(np.abs(center-1).mean(), .55)
        self.assertGreater(center.mean(), .5)
        np.testing.assert_allclose(a["residual_m"], b["residual_m"], atol=1.e-5)
        np.testing.assert_allclose(a["fitted"], b["fitted"][::-1], atol=1.e-6)
        np.testing.assert_array_equal(a["valid"], b["valid"])

    def test_dense_slopes_and_switches(self):
        pair, slopes = plates()
        n = pair.shape[-1]
        init = np.rint(np.indices((n, n))[1]/5)
        field = np.broadcast_to(slopes[:, None, None, :], (2, n, n, 2))
        a = refine(pair, init, field, steps=6, affine=False, max_update_m=.5)
        b = refine(pair, init, slopes, steps=6, affine=False, max_update_m=.5)
        np.testing.assert_allclose(a["residual_m"], b["residual_m"], atol=1.e-6)
        self.assertLessEqual(np.abs(a["delta_m"]).max(), .500001)
        self.assertEqual(a["gain"][0], a["gain"][1])
        noop = refine(pair, init, slopes, photo=False, curvature=0., steps=3)
        np.testing.assert_array_equal(noop["residual_m"], init)

    def test_degenerate_and_range(self):
        pair, slopes = plates()
        z = np.zeros((32, 32))
        for data, s in ((pair, [[.1, .1], [.1, .1]]), (pair*0+.4, slopes),
                        (pair*np.nan, slopes)):
            t = refine(data, z, s)
            self.assertFalse(t["valid"].any())
            np.testing.assert_array_equal(t["residual_m"], z)
        for value in (-60., 60.):
            out = refine(pair, z+value, slopes, steps=2)
            self.assertLessEqual(np.abs(out["residual_m"]).max(), 60.)
        with self.assertRaises(ValueError):
            refine(pair, z+60.01, slopes)
        with self.assertRaises(ValueError):
            refine(pair, z, slopes, device="cuda")
        with self.assertRaises(TypeError):
            refine(pair, z, slopes, truth=z)


if __name__ == "__main__":
    unittest.main()
