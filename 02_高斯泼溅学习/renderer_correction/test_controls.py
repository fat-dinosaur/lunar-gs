"""Preflight controls are independent of the randomized families and renderer scores."""
import unittest
from framework import PLAN, Trial, base, torch, np

def warmup():
    y, x = np.indices((48, 48))
    return np.array([.42+.13*np.cos(.5*x+.17*y+q) for q in (-.19, .19)])


class Checks(unittest.TestCase):
    def test_native_parity(self):
        data = warmup()
        ref, trial = base.Scene(data, 20.), Trial(data)
        for method in ("layers", "pull"):
            expected = ref.fit("gs" if method == "layers" else "pull", 0, True, True, 0, 0,
                               checkpoints=(25, 100))
            actual, times, _ = trial.run(method, "learn")
            self.assertTrue((np.diff(times) > 0).all())
            for step in expected:
                np.testing.assert_array_equal(actual[step], expected[step])

    def test_material_toggle(self):
        scene = Trial(warmup())
        seen = []
        layer = scene.models["layers"]
        def observe(z, g):
            seen.append(g.detach().clone())
            return layer(z, g)
        scene.models["layers"] = observe
        for mode in ("fixed", "learn"):
            seen.clear()
            scene.run("layers", mode, 4)
            self.assertTrue(torch.equal(seen[0], scene.c0))
            self.assertEqual(torch.equal(seen[-1], scene.c0), mode == "fixed")

    def test_vertical_and_horizontal(self):
        scene = Trial(warmup())
        y, x = torch.meshgrid(torch.arange(48), torch.arange(48), indexing="ij")
        mask = scene.cam.inside.expand(2, 48, 48)
        d = (y == 25).float()
        vertical, horizontal = .1+.8*d, .4+.25*torch.sin(.6*x)
        methods = dict(scene.models, pull=lambda z, g: scene.cam(z[None], g[None])[0][0])
        for name, render in methods.items():
            response = (render(.25*d, vertical)-render(d*0., vertical))[mask].abs().max()
            if name in ("pull", "post", "prototype", "mass_post"):
                self.assertLess(float(response), 1.e-5)
            else:
                self.assertGreater(float(response), 1.e-5)
            full = render(d*0+.25, horizontal)-render(d*0., horizontal)
            self.assertGreater(float(full[mask].abs().max()), .005)


if __name__ == "__main__":
    unittest.main()
