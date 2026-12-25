"""Run locally with python -B -m unittest test_response -v."""
import unittest

import design as d
from fit import DETACHED, budgets, direct
from measure import pair, plane

np, torch, sol = d.np, d.torch, d.solver


class Gradient(unittest.TestCase):
    def test_even_gradient(self):
        images, init, slopes = map(torch.from_numpy, d.pilot())
        z = init.requires_grad_()
        color = images.mean(dim=0)
        args = (slopes, torch.ones_like(z, dtype=torch.bool), .6)
        plain = sol._Normalized(*args)
        signal, _, tau = plain.render(z, color)
        index, k = plain.footprint(z)

        def vjp(model, target):
            predicted = model.render(z, color)[0]
            torch.testing.assert_close(predicted, signal, atol=1.e-13, rtol=0.)
            diff = predicted-target
            total = .5*(.045**2*((1.+(diff/.045).square()).sqrt()-1.)).sum()
            return torch.autograd.grad(total, z)[0]

        def gather(x):
            return x.flatten(1).gather(1, index.flatten(1)).view_as(k)

        def factor(x):
            return -torch.expm1(-x)/x

        g = vjp(plain, images)
        torch.testing.assert_close(vjp(DETACHED(*args), images), g, atol=1.e-11, rtol=0.)
        for p in (.125, .5, .875):
            model = sol.phase_model(p)(*args)
            plus = vjp(model, images)
            minus = vjp(model, images.flip(0))
            near, far = (1.-p)*tau, p*tau
            self.assertGreater(float(torch.minimum(near, far).detach().min()), 1.e-4)
            diff = signal-images
            w = .5*diff/torch.sqrt(1.+(diff/.045).square())
            weight = (factor(near)-torch.exp(-near)*factor(far))/(-2.*torch.expm1(-tau))
            jac = k*(color.view(1, -1, 1)-gather(signal))*gather(weight*w)
            layer = jac.sum(dim=(0, 2)).view_as(z).detach()
            self.assertGreater(float(layer.abs().max()), 1.e-8)
            self.assertLess(abs(float(layer.sum())), 1.e-11)
            torch.testing.assert_close(plus-g, layer, atol=1.e-11, rtol=0.)
            torch.testing.assert_close(.5*(plus+minus), layer, atol=1.e-11, rtol=0.)
            torch.testing.assert_close(.5*(plus-minus), g, atol=1.e-11, rtol=0.)

    def test_detach_preserves_nonflat_forward(self):
        x, _, s = d.pilot()
        z = torch.tensor(2.5*(x[0]-.2), dtype=torch.float32, requires_grad=True)
        c = torch.tensor(x[1], dtype=torch.float32)
        args = torch.tensor(s, dtype=torch.float32), torch.ones_like(z, dtype=torch.bool), .6
        observed = torch.ones_like(torch.tensor(x), dtype=torch.bool)
        a, b = (m(*args).render(z, c, observed) for m in (sol.old._Splat, DETACHED))
        for left, right in zip(a, b, strict=True):
            self.assertTrue(torch.equal(left, right))
        diff = torch.autograd.grad((a[0]-b[0]).sum(), z)[0]
        self.assertGreater(float(diff.norm()), .001)

    def test_integer_shift_and_pilot(self):
        self.assertEqual(budgets(), {"gs": 40, "normalized": 49, "inverse": 56})
        args = d.pilot()
        baseline = direct(*args, "gs", 0)
        for method in (*d.PHASES, "detach", "normalized", "inverse"):
            other = direct(*args, method, 0, control=baseline)
            np.testing.assert_array_equal(other["height_m"], args[1])


class Pairing(unittest.TestCase):
    def test_counterexample(self):
        # The same downward error improves one side but leaves the odd part intact.
        p, u = -.8*d.H-.01, .8*d.H-.01
        row = pair(p, u, d.H)
        self.assertAlmostEqual(row["e_mean_m"], -.01)
        self.assertAlmostEqual(row["e_shape_m"], 0.)
        self.assertAlmostEqual(row["a_const_m"], -.01)
        self.assertAlmostEqual(row["o_response"], .8)
        self.assertAlmostEqual(row["pit_less_e_mean_m"], row["o_mae_m"])
        self.assertAlmostEqual(row["o_centered_response"], .8)
        flat = plane(np.full_like(p, .4), .4)
        self.assertEqual(flat["mae_m"], 0.)

    def test_physical_axes(self):
        self.assertAlmostEqual(d.reference("balanced")[0][d.D].mean(), 0.)
        for name, other in d.OPPOSITE.items():
            np.testing.assert_array_equal(d.INITIAL[name], -d.INITIAL[other])
        for case in d.CASES:
            x, row = d.scenes(1, 31, case)
            self.assertLessEqual(row["max_residual_m"], 1.e-11)
            self.assertEqual(row["swap_rms"] == 0., case != "lit")
            self.assertEqual(np.array_equal(x["flat"], x["hill"]), case == "null")


if __name__ == "__main__":
    unittest.main()
