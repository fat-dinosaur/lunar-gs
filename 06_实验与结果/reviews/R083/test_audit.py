"""Synthetic inequality checks and independent aggregate enumerations for R083."""
from fractions import Fraction as Q
from itertools import combinations, product
import json
from pathlib import Path
import unittest

from .analyze import contrast, encode
from .bounds import GATE, N, coupled_min, cuts, independent_min, slopes
from .public import TARGETS, predictions, sources


class Lemmas(unittest.TestCase):
    def test_caps(self):
        # Hypothetical scalar discrepancies, independent of all public data.
        values = [Q(i, 3) for i in range(-18, 19, 2)]
        def price(x):
            return min(abs(x), 5)
        for a, b, shift in product(values, repeat=3):
            initial = price(a)-price(b)
            after = price(a+shift)-price(b+shift)
            capacity = min(5, abs(a-b))
            self.assertLessEqual(abs(after), capacity)
            self.assertLessEqual(abs(after-initial), 2*min(capacity, abs(shift)))

    def test_common_phase(self):
        # Invented sub-millimetre values. Average every open interval of
        # constant rounding, using a SINGLE phase for all vertices.
        p = [Q(-27, 7), Q(1, 3), Q(1, 7), Q(2), Q(7, 2)]
        edges = list(combinations(range(5), 2))
        breaks = sorted({Q(), Q(1), *((-x) % 1 for x in p)})
        errors = [Q() for _ in edges]
        for l, r in zip(breaks, breaks[1:]):
            v = [(x+(l+r)/2)//1 for x in p]
            for k, (a, b) in enumerate(edges):
                errors[k] += (r-l)*abs(v[a]-v[b]-p[a]+p[b])
        for k, (a, b) in enumerate(edges):
            f = (p[a]-p[b]) % 1
            self.assertEqual(errors[k], 2*f*(1-f))
            self.assertLessEqual(errors[k], Q(1, 2))

    def test_reset_invalid_for_shared_policy(self):
        nominal = [Q(1, 50)]*N
        other = [Q(1, 4)] + [Q(-1, 200)]*(N-1)
        lower = min(sum(nominal), sum(other))/N
        self.assertGreater(lower, GATE)
        self.assertLess(sum(other[1:]), 0)
        self.assertTrue(independent_min(lower, nominal)["gate_certified"])
        self.assertFalse(coupled_min(lower, [Q(1, 4)]*N)["gate_certified"])

    def test_joint_counterexample(self):
        # Distinct parameter values break separate margins, never all at once.
        family = [(Q(1, 200), Q(1, 50)), (Q(1, 50), Q(1, 200))]
        self.assertTrue(all(min(x) < GATE for x in zip(*family)))
        self.assertFalse(any(max(x) < GATE for x in family))
        self.assertTrue(all(min(x) > 0 for x in family))


class PublicAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, manifest, cls.summary, cls.channels, h = sources()
        cls.t = predictions(cls.spec, manifest, cls.summary, h)
        cls.out = json.loads(Path(__file__).with_name("results.json").read_bytes())

    def test_reproduction(self):
        self.assertEqual(encode(), Path(__file__).with_name("results.json").read_bytes())

    def test_all_orbit_pairs(self):
        # Recompute separately in global weights. Check every omitted orbit.
        worlds = list(combinations(range(N), 2))
        joint = set(worlds)
        for name in TARGETS:
            _, _, key, sign = contrast(self.spec, name)
            e = self.summary["groups"]["same_disc"]["common"]["pairs"][key]["5"]["exact"]
            gains = [sign*Q(x) for x in e["orbit_gain_m"]]
            caps = [d["capacity"] for d in self.t[name]]
            success, counter, neg, reverse = set(), 0, 0, 0
            for bad in worlds:
                contributions = [(-caps[i] if i in bad else v)/N for i, v in enumerate(gains)]
                lower = sum(contributions)
                each_drop = [sum(contributions[:i]+contributions[i+1:])*N/(N-1) for i in range(N)]
                if lower > GATE and min(each_drop) > 0:
                    success.add(bad)
                upper = lower + sum(self.t[name][j]["support"] for j in bad)/(1000*N)
                counter += upper < GATE
                neg += upper < 0
                reverse += lower > -GATE
            joint &= success
            expected = self.out["targets"][name]["breakdown"]
            self.assertEqual((len(success), counter, neg, reverse),
                             (expected["pair_gate_guaranteed"],
                              expected["pairs"]["ten"]["attainable_below_mm"],
                              expected["pairs"]["zero"]["attainable_below_mm"], 78))
            self.assertEqual(len(success)+counter, 78)
            self.assertEqual(neg, 9 if name == "gs" else 0)
            self.assertEqual(neg, len(expected["negative_pairs"]))
        self.assertEqual(len(joint), 4)

    def test_cut_enumeration(self):
        # Also enumerate the full 32 signed corners, not only 16 complements.
        t = self.t["gs"]
        values = []
        for beta in product((-1, 1), repeat=5):
            values.append([sum(2*w*abs(beta[i-1]-beta[j-1]) for (i, j), w in d["slots"].items())
                           for d in t])
        self.assertEqual(len(cuts(t)), 16)
        for omit, (shared, separate) in zip((None, *range(N)), slopes(t), strict=True):
            subset = [i for i in range(N) if i != omit]
            self.assertEqual(shared, max(sum(row[i] for i in subset) for row in values)/len(subset))
            self.assertEqual(separate, sum(max(row[i] for row in values) for i in subset)/len(subset))
            self.assertLessEqual(shared, separate)

    def test_exact_radii(self):
        for name in TARGETS:
            v = self.out["targets"][name]
            i, _, _, sign = contrast(self.spec, name)
            case = self.channels["contrasts"][i]
            k = int(sign == -1)
            full = sign*Q(case["channel"]["0.5"]["outer_m"][k])-Q(1, 10**9)
            for omit, (s, t) in zip((None, *range(N)), slopes(self.t[name]), strict=True):
                margin = full-GATE if omit is None else (
                    N*full-self.t[name][omit]["capacity"])/(N-1)
                for slope, field in ((s, "shared_extra_um"), (t, "by_orbit_extra_um")):
                    extra = self.out["joint"]["half_channel"][field]
                    self.assertGreater(margin, slope*extra/10**6)
            self.assertTrue(v["channel"]["1"]["witness_below_10mm"])
            self.assertGreater(v["channel"]["1"]["full_lb_um"], 0)
            self.assertGreater(v["frame"]["loo_lb_um"], 0)
            self.assertTrue(v["arbitrary_orbit"]["gate_certified"])
            self.assertGreaterEqual(v["arbitrary_frame_budget"]["any_frames"], 8)

    def test_grid_and_outer(self):
        other = self.out["prior_minus_gs_common_3m"]
        self.assertLess(other["negative_ub_um"], 0)
        self.assertGreater(other["positive_lb_um"], 0)
        for index in other["indices"]:
            row, col = divmod(index, 17)
            self.assertLessEqual((row-8)**2 + (col-8)**2, 16)
        for name, v in self.out["targets"].items():
            for radius, policies in v["horizontal"].items():
                for mode, data in policies.items():
                    self.assertLess(data["continuous_service_lb_um"], 0)
                    self.assertFalse(data["witness_negative"])
                    self.assertGreater(data["grid"]["loo_lb_um"], 0)
                    fail = (name, radius, mode) == ("gs", "6", "orbit_disk")
                    self.assertEqual(data["witness_below_10mm"], fail)
                    self.assertEqual(data["grid"]["gate_certified"], not fail)


if __name__ == "__main__":
    unittest.main(verbosity=2)
