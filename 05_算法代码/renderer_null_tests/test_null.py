"""Regression checks for the frozen synthetic challenge. No authors' modules required."""
import unittest

import score
import theory
from score import np


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        score.verify()
        cls.fd = score.read_csv("differences.csv")
        cls.raw = score.read_json("fields.json")
        cls.verdict = score.read_json("verdict.json")
        cls.cases = score.read_json("conditions.json")
        cls.stats, cls.profiles = score.metrics(cls.cases, cls.raw)
        cls.lookup = {(x["case"], x["method"]): x for x in cls.stats}

    def test_three_worlds_same_observation(self):
        # Independent inverse ray lookup into a horizontally extended strip.
        x, y = score.X, score.Y
        for t in (.5+.15*np.cos(np.pi*y/2), .5+.14*np.cos(np.pi*y/6)+.07*np.cos(np.pi*y/2+.55)):
            for c in (1, -1, 0):
                for s in (-.4, .4):
                    h = .25*c*np.sin(2*np.pi*(y+.5)/8)
                    u = x-s*h/2+2
                    k = np.floor(u).astype(int)
                    d = u-k
                    pad = np.pad(t, ((0, 0), (2, 2)), mode="edge")
                    recovered = pad[y, k]*(1-d)+pad[y, k+1]*d
                    np.testing.assert_allclose(recovered, t, atol=2.e-16, rtol=0)

    def test_fd_null_and_step_stability(self):
        self.assertEqual(len(self.fd), 144)
        for r in self.fd:
            if r["mode"] == "DC" or r["renderer"] in ("point", "mass"):
                self.assertLess(float(r["rms_dI_per_m"]), 1.e-10)
            self.assertLess(abs(float(r["d_self_loss_per_m"])), 2.e-10)
        probes = score.probe_stats()
        for r in probes:
            self.assertEqual(r["fd_nonzero"], r["renderer"] in ("forward", "depth_only"))

    def test_height_sign_flip_and_scaling(self):
        signs = {}
        for r in self.fd:
            if r["mode"] == "V" and r["renderer"] == "forward":
                ident = tuple(r[k] for k in ("texture", "psf", "eps_m"))
                signed = float(r["d_loss_per_m"])*int(r["sign"])
                self.assertLess(signed, 0)
                self.assertEqual(signs.setdefault(ident, signed), signed)
        self.assertEqual(len(signs), 12)
        for row in self.stats:
            self.assertAlmostEqual(row["core_disp_rms_px"], .8/2*row["core_rms_m"])

    def test_full_and_fixed_centers_equal(self):
        rows = score.probe_stats()
        for x in rows:
            if x["renderer"] == "forward":
                other = next(y for y in rows if y["renderer"] == "depth_only"
                             and x["psf"] == y["psf"] and x["texture"] == y["texture"])
                for k in ("rms_dI_per_m", "d_loss_per_m", "minimum_loss"):
                    self.assertAlmostEqual(x[k], other[k], delta=1.e-10)
                self.assertTrue(x["boundary"])
                self.assertGreater(x["minimum_a_m"], 0)
                self.assertLess(x["minimum_loss"], x["zero_loss"])

    def test_theory_after_seal(self):
        check = theory.check()
        for blur in ("0", "1"):
            self.assertLess(check[blur]["rms_dI_per_m_abs_diff"], 1.e-10)
            self.assertLess(check[blur]["d_loss_per_m_abs_diff"], 1.e-10)
        self.assertLess(check["first_step_abs_diff_m"], 1.e-6)

    def test_support_and_frozen_verdict(self):
        self.assertEqual(len(self.stats), 125)
        self.assertEqual(score.decision(self.stats), self.verdict)
        self.assertEqual(len(self.verdict), 4)
        for entry in self.verdict.values():
            self.assertTrue(entry["core_complete"] and entry["artifact"])
            self.assertGreater(entry["mode_m"], 0)
        for row in self.stats:
            if row["primary"] and not row["init"]:
                self.assertEqual(row["core_usable"], 576)
                if row["method"] in ("regularizer", "inverse_pair", "inverse_joint"):
                    self.assertLess(row["core_rms_m"], 1.e-8)

    def test_controls(self):
        def value(t, k="core_mode_m"):
            c = next(i for i, row in self.cases.items() if row["texture"] == t)
            return self.lookup[c, "forward"][k]
        a = self.lookup["C12", "forward"]["core_mode_m"]
        self.assertAlmostEqual(value("negative"), a, delta=1.e-6)
        self.assertAlmostEqual(value("shift"), -a, delta=1.e-6)
        self.assertEqual(value("constant", "n_valid"), 0)
        self.assertTrue(.3 < value("horizontal", "core_mean_m") < .6)
        self.assertAlmostEqual(self.lookup["C00", "forward"]["core_mode_m"], a, delta=1.e-6)

    def test_counterfactual_is_not_ground_truth_improvement(self):
        for row in self.stats:
            if row["init"]:
                self.assertAlmostEqual(row["world_plus_rmse_m"], row["core_rms_m"])
        base = self.lookup["C16", "forward"]
        self.assertLess(base["final_rmse_m"], base["init_rmse_m"])
        self.assertGreater(base["world_plus_rmse_m"], .05)

    def test_scores_replay(self):
        for path, blob in score.outputs().items():
            self.assertEqual((score.HERE/path).read_bytes(), blob, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
