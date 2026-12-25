"""Deterministic regression checks; no new rendered scenes."""
import json
import math
import unittest

# This import caps the thread counts before numpy/scipy load.
from run import CFG, HERE, algebra, np, targets
from theory import Noise, free_offsets, norm, performance


class Detection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE/"results.json").read_text("utf8"))
        cls.cases = cls.data["cases"]

    def test_covariance_and_tail_integration(self):
        noises = {k: Noise(CFG["noise_sd"], *p) for k, p in CFG["covariances"].items()}
        self.assertLess(algebra(noises), 1e-10)
        for args in [(0., 0., 0.), (1., 1., 0.), (1., 0., -1.)]:
            with self.assertRaises(ValueError):
                Noise(*args)

    def test_exact_targets_and_null(self):
        t = targets(CFG)
        self.assertAlmostEqual(performance(t["d_accuracy"], t["z_alpha"])["accuracy"], .95)
        self.assertAlmostEqual(performance(t["d_power"], t["z_alpha"])["power"], .90)
        self.assertEqual(set(self.cases), set(CFG["cases"]))
        for scene in ("null0", "null37", "null90", "null_row", "no_parallax"):
            for result in self.cases[scene]["by_noise"].values():
                self.assertEqual(result["d"], 0.)
                self.assertEqual(result["accuracy"], .5)
                self.assertAlmostEqual(result["power"], .05)

    def test_arbitrary_dc_and_whitened_balls(self):
        noise = Noise(.6, .23, .7)
        delta = np.arange(18, dtype=float).reshape(2, 3, 3)/7
        shifted = delta + np.array([6., -9.])[:, None, None]
        self.assertAlmostEqual(free_offsets(shifted, noise), free_offsets(delta, noise))
        # A contrast of length 2, two radius-1 balls meet at its midpoint.
        u = np.array([1., -1.])/math.sqrt(2)
        self.assertAlmostEqual(norm((2*u-u) - u), 0.)
        self.assertAlmostEqual(norm((2*u-.25*u) - .25*u), 1.5)

    def test_endpoint_slope_counterexamples(self):
        # g(t)=sin(pi t) has a large tangent but identical endpoints.
        self.assertAlmostEqual(math.sin(2*math.pi) - math.sin(0), 0.)
        self.assertGreater(2*math.pi*math.cos(0), 6)
        # g(t)=cos(pi t/2) has zero tangent and separated endpoints.
        self.assertEqual(-math.pi*math.sin(0), 0.)
        self.assertAlmostEqual(math.cos(math.pi)-math.cos(0), -2.)
        # Empirical counterexample on the registered finite pair.
        r = self.cases["weak37"]["by_noise"]["correlated"]
        self.assertLess(r["d"], targets(CFG)["d_accuracy"])
        self.assertGreater(r["tangent_d_flat"], targets(CFG)["d_accuracy"])

    def test_bounds_and_scaling(self):
        for k in CFG["covariances"]:
            weak = self.cases["weak37"]["by_noise"][k]
            self.assertAlmostEqual(weak["d"], .02*self.cases["strong37"]["by_noise"][k]["d"])
            b = self.data["continuous_shift"][k]
            self.assertLessEqual(b["lower"]["power"], b["upper"]["power"])
            self.assertLessEqual(b["upper"]["power"], weak["power"])
            for row in b["score_ranges"]:
                self.assertLessEqual(row["midpoint_error"], row["interp_bound"]+1e-9)
            for case in self.cases.values():
                v = case["by_noise"][k]
                self.assertLessEqual(v["offset_d"], v["d"]+1e-10)
                for end in ("flat", "pit"):
                    r = v["tangent_error_"+end]
                    self.assertLessEqual(abs(v["d"]-v["tangent_d_"+end]), r+1e-10)
                    if "tangent_uniform_bound" in v:
                        self.assertLessEqual(r, v["tangent_uniform_bound"]+1e-10)


if __name__ == "__main__":
    unittest.main()
