"""Numerical controls. No optimizer or terrain input."""
import unittest
from measure import (DT, H, W, X, Y, camera, fields, finite, image, jumps, minimal,
                     peak, torch)
from observability import observe
from scalar import compose, slopes
from row_splat import RowSplat
from source import src


class Nullspace(unittest.TestCase):
    def test_algebra_and_autograd(self):
        rows, errors = finite()
        self.assertEqual(len(rows), 80)
        self.assertLess(errors["analytic_fd"], 2e-6)
        self.assertLess(max(errors["analytic_ad"], errors["exact_change"]), 1e-10)
        mixed = next(r for r in rows if r["direction"] == "opposed" and r["x"] == X)
        self.assertLess(mixed["ad"], min(mixed["left"], mixed["right"]))

    def test_balanced_directions(self):
        cam = camera()
        g, d, _, _, _ = fields()
        d = 2*d-1   # |d| constant, but the coordinate branches differ.
        t = torch.tensor(0., dtype=DT, requires_grad=True)

        def at(step):
            return image("Layers", cam, .5+step*d, g, False)[1, Y, X]

        ref = slopes(X, Y, W, g[:, 0].tolist(), d[:, 0].tolist(), .5, 20.)
        eps = 2.**-20
        ad = float(torch.autograd.grad(at(t), t)[0])
        left = float((at(0.)-at(-eps))/eps)
        right = float((at(eps)-at(0.))/eps)
        self.assertAlmostEqual(left, ref["left"], delta=2e-6)
        self.assertAlmostEqual(right, ref["right"], delta=2e-6)
        self.assertAlmostEqual(left, right, delta=2e-6)
        self.assertAlmostEqual(ad, ref["autograd"], places=12)
        self.assertGreater(abs(ad-ref["right"]), .01)
        print("balanced L/R/AD", left, right, ad)

    def test_pull_spline(self):
        base = camera()
        cam = src.Pull(H, W, (-20., 20.), base.opt, src.MAXIMUM, spline=True, dtype=DT)
        g, _, gx, x, y = fields()
        z = .7*torch.sin(x*.57+y*.35)
        for psf in (False, True):
            self.assertLess(peak(image("Pull", cam, z, g, psf)-image("Pull", cam, 0*z, g, psf)), 1e-10)
            self.assertGreater(peak(image("Pull", cam, z, gx, psf)-image("Pull", cam, 0*z, gx, psf)), .01)

    def test_two_deposits(self):
        samples = {s["case"]: s for s in minimal()}
        up, down = samples["separate"], samples["swap"]
        self.assertAlmostEqual(up["Layers"], down["reversed"], places=12)
        self.assertGreater(up["Layers"]-down["Layers"], .09)
        for row in samples.values():
            self.assertAlmostEqual(row["mass_mean"], row["fixed"], places=12)
            self.assertAlmostEqual(row["alpha"], up["alpha"], places=12)

    def test_common_plane_and_mixing(self):
        g = [0., 1.]
        self.assertAlmostEqual(slopes(0, 0, 1, g, [1., 1.], 0., 0.)["right"], 0., places=12)
        self.assertGreater(slopes(0, 0, 1, g, [0., 1.], 0., 0.)["right"], .01)
        # Both source heights in the same layer interval. Discrete K varies off-axis.
        z = [0., .25]
        a, b = [compose(X+4, 0, W, g, p, 20.) for p in ([0., 0.], z)]
        self.assertGreater(abs(a["mass_mean"]-b["mass_mean"]), 1e-4)
        a, b = [compose(X+4, 0, W, [.6]*2, p, 20.) for p in ([0., 0.], z)]
        self.assertAlmostEqual(a["normal"], b["normal"], places=12)
        self.assertGreater(abs(a["raw"]-b["raw"]), 1e-5)

    def test_cutoff(self):
        last = jumps()[-1]
        self.assertGreater(abs(last["Layers_central"]), 10.)
        self.assertLess(abs(last["fixed_jump"]), 1e-12)

    def test_null_and_positive(self):
        cam = camera()
        g, d, gx, x, y = fields()
        h = torch.sin(.6*x+.35*y)*.9
        for k in ("fixed", "Pull"):
            self.assertLess(peak(image(k, cam, h, g)-image(k, cam, h*0, g)), 1e-10)
            self.assertGreater(peak(image(k, cam, h, gx)-image(k, cam, h*0, gx)), .01)
        self.assertGreater(peak(image("Layers", cam, h, g)-image("Layers", cam, h*0, g)), .01)

    def test_prototype_gradients(self):
        cam = camera()
        g, _, gx, x, y = fields()
        field = .14*torch.sin(.23*x+.19*y)
        model = RowSplat(cam, src.Layers)
        def scalar(zscale, blend):
            out = model(zscale*field, blend*g+(1-blend)*gx)
            return out[1, 3:-3, 7:-7].square().mean()
        inputs = tuple(torch.tensor(a, dtype=DT, requires_grad=True) for a in (.83, .31))
        self.assertTrue(torch.autograd.gradcheck(scalar, inputs, eps=1e-6, atol=1e-9, rtol=1e-5))
        dz, dg = torch.autograd.grad(scalar(*inputs), inputs)
        self.assertGreater(min(abs(float(dz)), abs(float(dg))), 1e-7)

    def test_material_and_disparity(self):
        result = observe()
        for k in ("Layers", "Pull", "fixed"):
            self.assertLess(result["vertical"][k]["cancellation_error"], 1e-10)
            self.assertGreater(result["horizontal"][k]["odd"]["rms"], .03)
        self.assertLess(result["vertical"]["fixed"]["odd"]["max"], 1e-10)
        self.assertGreater(result["vertical"]["Layers"]["odd"]["rms"], 1e-4)
        mix = result["mixed_center_pre_psf"]
        self.assertAlmostEqual(mix["Layers"], mix["expected_Layers"], places=12)
        self.assertAlmostEqual(mix["fixed"], 0., places=12)


if __name__ == "__main__":
    unittest.main()
