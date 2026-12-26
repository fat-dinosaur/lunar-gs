"""Independent analytic checks, no scored scenes required."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relief_inverse import refine, relief_inverse as inv
from relief_update import refine as gs

SLOPES = np.array([[-.34, -.07], [.17, .12]])


def plate(n=25, h=1.):
    y, x = np.mgrid[:n, :n]
    data = []
    for a, b in SLOPES:
        u, v = x-a*h/2, y-b*h/2
        data.append(.47+.09*np.sin(.8*u+.21*v)+.06*np.cos(.37*u-.62*v))
    return np.stack(data), np.zeros((n, n))


class GradientTests(unittest.TestCase):
    def test_ramp_units_and_knot(self):
        y, x = np.mgrid[:19, :19]
        data = torch.tensor(np.stack([2.*x-3.*y]*2))
        s = torch.tensor(SLOPES)[:, None, :]
        h = torch.tensor(1.2, dtype=torch.double, requires_grad=True)
        for kind in ("linear", "cubic"):
            value = inv._pull(data, 9.+s*h/2., kind)
            d = torch.autograd.grad(value.sum(), h)[0]
            self.assertAlmostEqual(d.item(), (2*s[..., 0]-3*s[..., 1]).sum().item()/2, places=9)
        # Nonlinear samples. Bilinear selects the right derivative at an
        # integer. Cardinal cubic uses the centred derivative.
        img = torch.tensor(np.stack([x*x*1.]*2))
        uv = torch.full((2, 1, 2), 8., dtype=torch.double, requires_grad=True)
        for kind, expect in (("linear", 17.), ("cubic", 16.)):
            d = torch.autograd.grad(inv._pull(img, uv, kind).sum(), uv)[0]
            self.assertAlmostEqual(d[0, 0, 0].item(), expect)

    def test_finite_differences(self):
        frames = torch.tensor(plate()[0])
        uv = torch.tensor([[[7.3, 8.6], [10.51, 13.8]], [[8.8, 9.3], [9.32, 11.69]]])
        uv = uv.double()
        s = torch.tensor(SLOPES)[:, None]
        for kernel in ("linear", "quad", "cubic", "sinc"):
            obj = inv._Pair(frames, torch.isfinite(frames), uv, .4, torch.ones_like(frames), kernel)
            for gray in (None, torch.tensor([.31, .39], dtype=torch.double)):
                def term(h):
                    return obj.loss(uv+h*s/2, gray)
                z = torch.tensor(.17, dtype=torch.double, requires_grad=True)
                d = torch.autograd.grad(term(z), z)[0].item()
                finite = ((term(.170001)-term(.169999))/2.e-6).item()
                self.assertGreater(abs(d), 1.e-8)
                self.assertAlmostEqual(d, finite, delta=1.e-9)

    def test_no_splat_in_backward(self):
        from unittest.mock import patch
        frames, z = plate()
        original = inv.ref._Splat.render
        calls = []
        def guarded(*args, **kwargs):
            calls.append(torch.is_grad_enabled())
            return original(*args, **kwargs)
        with patch.object(inv.ref._Splat, "render", guarded):
            out = refine(frames, z, SLOPES, steps=9)
        self.assertTrue(calls and not any(calls))
        self.assertGreater(out["residual_m"][5:-5, 5:-5].mean(), .2)

class InterfaceTests(unittest.TestCase):
    def test_odd_size_and_swaps(self):
        frames, z = plate(97)
        before = torch.get_num_threads()
        rng = torch.get_rng_state()
        a = refine(frames, z, SLOPES)
        b = refine(frames[::-1], z, SLOPES[::-1])
        self.assertEqual(before, torch.get_num_threads())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(a["warped"].shape, (2, 97, 97))
        np.testing.assert_allclose(a["residual_m"], b["residual_m"], atol=1.e-6)
        np.testing.assert_array_equal(a["valid"], b["valid"])
        self.assertLess(np.mean(np.abs(a["residual_m"][8:-8, 8:-8]-1)), .7)

    def test_equal_initial_and_prior(self):
        frames, z = plate()
        z[:] = np.rint(np.indices(z.shape)[1]/4.)
        frames[:, 10:12, 14:18] = np.nan
        z[7, 8] = np.nan
        for cfg in (dict(steps=0), dict(photo=False, steps=13)):
            a, b = (fn(frames, z, SLOPES, **cfg) for fn in (gs, refine))
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_missing_dense_and_bounds(self):
        frames, z = plate()
        field = np.broadcast_to(SLOPES[:, None, None], (2, *z.shape, 2)).copy()
        field[0, :, :, 1] += np.linspace(-.10, .10, len(z))
        frames[0, 5:8, 7:12] = np.nan
        z[12:14, 14] = np.nan
        z[3, 3], z[17, 17] = -60., 60.
        reference = gs(frames, z, field, steps=0)
        for options in (dict(method="joint"), dict(method="difference"),
                        dict(kernel="quad"), dict(kernel="linear"), dict(kernel="sinc")):
            fit = refine(frames, z, field, steps=7, **options)
            for key in ("init_m", "valid", "gain", "bias"):
                np.testing.assert_array_equal(fit[key], reference[key])
            self.assertFalse(fit["matched"][6, 9])
            self.assertLessEqual(np.nanmax(np.abs(fit["residual_m"])), 60.)
            self.assertLessEqual(np.nanmax(np.abs(fit["delta_m"])), 2.50001)
            np.testing.assert_array_equal(fit["residual_m"][~fit["valid"]], z[~fit["valid"]])
            self.assertTrue(np.isfinite(fit["warped"][:, fit["matched"]]).all())

    def test_invalid_and_null(self):
        frames, z = plate()
        for cfg in (dict(device="cuda"), dict(steps=-1), dict(kernel="bogus"),
                    dict(method="joint", mismatch=True), dict(max_update_m=-1.)):
            with self.assertRaises(ValueError):
                refine(frames, z, SLOPES, **cfg)
        with self.assertRaises(TypeError):
            refine(frames, z, SLOPES, truth=z)
        for data, slope in [(frames, np.zeros((2, 2))), (frames*np.nan, SLOPES)]:
            result = refine(data, z, slope)
            self.assertFalse(result["valid"].any())
            np.testing.assert_array_equal(result["residual_m"], z)


if __name__ == "__main__":
    unittest.main()
