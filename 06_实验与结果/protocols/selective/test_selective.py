"""Deterministic checks on invented tuples. No project imports or observations."""

from fractions import Fraction as Q
from itertools import product
from math import comb, fsum, prod
import unittest

from decision import (ALPHA, CAL_ALPHA, PM, Case, assess, calibrated, choose, cutoffs,
                      p_joint, upper_bound)
from design import artificial, case_table, gate_power, joint_power, lower, mixtures


class Scoring(unittest.TestCase):
    def test_examples(self):
        cases = {r[0]: (r[1], *r[3:]) for r in list(case_table())[1:]}
        self.assertEqual(cases["cancel"][:4], (1, 0, 1, 0))
        self.assertEqual(cases["shift_bias"][:4], (1, 0, 1, 0))
        self.assertEqual(cases["false_M"][:4], (1, 0, 1, 0))
        self.assertEqual(cases["correct_common_mode"][:4], (0, .5, 0, 0))
        self.assertEqual(cases["label_only"][:4], (0, 1, 0, 0))
        self.assertEqual(cases["avoid_wrong_M"][:4], (0, 0, 0, 1))
        self.assertEqual(cases["partial_damage"][:4], (0, 0, 1, 1))
        self.assertEqual(cases["failed_run"][:4], (0, 0, 1, 1))
        self.assertEqual(cases["within_cap"][:4], (0, 0, 0, 0))

    def test_no_forged_keep_or_undefined_measurement(self):
        clean = [Case("K", True, 0, 20, 0)]*6
        for bad in (float("inf"), float("nan"), None, True):
            with self.assertRaises(ValueError):
                Case("G", False, bad, 20, 0)
        with self.assertRaises(ValueError):
            Case("G", True, 0, 30, 31)
        with self.assertRaises(ValueError):
            Case("R", True, 0, 20, 0)
        with self.assertRaises(ValueError):
            assess(clean, [Case("K", False, 0, 20, 0)]*6)
        with self.assertRaises(ValueError):
            assess(clean, clean[:5])

    def test_absolute_and_relative_boundaries(self):
        self.assertFalse(Case("G", True, -150, 200, 50).bad)
        self.assertTrue(Case("G", True, -150.01, 200, 50).bad)
        self.assertTrue(Case("G", True, 0, 200.01, 0).bad)
        self.assertTrue(Case("G", True, 0, 200, -50.01).bad)
        b = (Case("K", True, 100, 50, 0), Case("K", True, 0, 50, 0),
             Case("K", True, -25, 50, 0))*2
        s = (Case("G", True, 125, 50, 0),) + b[1:]
        self.assertFalse(assess(b, s)["H"])
        s = s[:1]+(Case("G", True, -1, 50, 0),)+s[2:]
        result = assess(b, s)
        self.assertTrue(result["Y"])
        self.assertEqual(result["reasons"], [("pair_regression", 0, 1)])
        for e, flagged in ((100, False), (101, True)):
            v = (Case("K", True, 0, 50, 0), Case("K", True, e, 50, 0),
                 Case("K", True, 0, 50, 0))*2
            self.assertEqual(assess(v, v)["H"], flagged)

    def test_baseline_failure_not_a_win(self):
        failed = [Case("X")]*6
        perfect = [Case("G", True, 0, 10, 0)]*6
        self.assertFalse(assess(failed, perfect)["W"])
        self.assertTrue(assess(failed, failed)["H"])

    def test_complete_design_counterexamples(self):
        results = {r[0]: r[1:] for r in mixtures()}
        self.assertEqual(results["rare_cost"][:4], (48, 192, 7, 0))
        self.assertLess(results["rare_cost"][-1], ALPHA)
        self.assertGreater(results["hide_hard"][-1], ALPHA)
        self.assertGreater(results["lose_F"][-1], ALPHA)
        self.assertLess(results["one_slot"][-2], .05)
        self.assertGreater(results["one_slot"][-1], ALPHA)

    def test_all_mixed_diameter_examples_preserve_lower_bounds(self):
        # Mix every two artificial triples. The synthetic baseline can be
        # scored as a policy against itself for its absolute qualification.
        for (a, b), (c, d) in product(artificial().values(), repeat=2):
            base, new = a+c, b+d
            y0 = assess(base, base)["Y"]
            out = assess(base, new)
            self.assertFalse(out["U"] and (out["H"] or out["R"]))
            self.assertEqual(out["U"], 4*out["W"])
            lower_bound = out["W"] - out["H"]
            delta = sum(bool(new[i].correct)-bool(base[i].correct) for i in PM)
            self.assertGreaterEqual(Q(delta, 4), lower_bound)
            self.assertGreaterEqual(out["Y"]-y0, lower_bound)
            self.assertGreaterEqual(out["Y"], 1-out["R"]-out["H"])


class Inference(unittest.TestCase):
    def test_three_critical_boundaries(self):
        self.assertEqual(cutoffs(288), (161, 7, 19))
        self.assertEqual(cutoffs(32)[1], -1)
        self.assertLessEqual(p_joint(288, 161, 7, 19), ALPHA)
        for x in ((160, 0, 0), (161, 8, 0), (161, 0, 20)):
            self.assertGreater(p_joint(288, *x), ALPHA)
        with self.assertRaises(ValueError):
            p_joint(288, 1100, 27, 0)

    def test_thresholds_using_pascal_recurrence(self):
        for p, target in ((Q(1, 20), 7), (Q(1, 10), 19)):
            row = [1]
            a, b = p.numerator, p.denominator
            for _ in range(288):
                row = [(b-a)*x+a*y for x, y in zip(row+[0], [0]+row)]
            for j in (target, target+1):
                self.assertEqual(Q(sum(row[:j+1]), b**288) <= ALPHA, j == target)
            if p == Q(1, 10):
                weighted = sum(max(0, k-38)*m for k, m in enumerate(row))
                self.assertEqual(upper_bound(288, p, 161), Q(4*weighted, 9*b**288))

    def test_quarter_credit_bound(self):
        # Exact iid distribution on 0, 1/4, 1/2, 3/4 and 1 with mean 0.1.
        row = [1]
        for _ in range(12):
            nxt = [0]*(len(row)+4)
            for k, m in enumerate(row):
                for step, num in enumerate((38, 7, 3, 1, 1)):
                    nxt[k+step] += num*m
            row = nxt
        for u in range(49):
            self.assertLessEqual(Q(sum(row[u:]), 50**12), upper_bound(12, Q(1, 10), u))

    def test_joint_power_by_complete_enumeration(self):
        # Artificial alpha for a nontrivial overlap with only 5^6 combinations.
        probs = (.2, .1, .05, .15, .5)  # W, H only, R only, H and R, neither
        a, b, c = cutoffs(6, Q(49, 50))
        brute = fsum(prod(probs[i] for i in t) for t in product(range(5), repeat=6)
                     if 4*t.count(0) >= a and t.count(1)+t.count(3) <= b
                     and t.count(2)+t.count(3) <= c)
        computed = joint_power(6, .2, .25, .2, .15, Q(49, 50))
        self.assertAlmostEqual(computed[-1], brute)
        self.assertTrue(0 < brute < 1)
        self.assertLessEqual(computed[-2], brute)
        with self.assertRaises(ValueError):
            joint_power(6, .5, .4, .4, .1)

    def test_power_and_nonmonotonicity(self):
        p = joint_power(288, .18, .015, .04, .01)
        # Independent exact multinomial enumeration in units of 1/200.
        # W, H only, R only, H & R, none have masses 36, 1, 6, 2 and 155.
        tails = {m: sum(comb(m, w)*36**w*155**(m-w) for w in range(41, m+1))
                 for m in range(262, 289)}
        ways = 0
        for j in range(8):  # both H and R
            for h in range(8-j):  # H only
                for r in range(20-j):  # R only
                    mult = comb(288, j)*comb(288-j, h)*comb(288-j-h, r)
                    ways += mult * 2**j * 6**r * tails[288-j-h-r]
        self.assertAlmostEqual(p[-1], float(Q(ways, 200**288)), places=12)
        self.assertGreater(p[-2], .83)
        self.assertLess(joint_power(256, .18, .015, .04, .01)[-1],
                        joint_power(248, .18, .015, .04, .01)[-1])
        self.assertEqual(joint_power(32, .18, .015, .04, .01)[-1], 0)

    def test_calibration_sparse_routes_and_fixed_order(self):
        self.assertEqual(6*CAL_ALPHA+ALPHA, Q(1, 20))
        self.assertFalse(calibrated(0, 0))
        for misses, n in enumerate((61, 83, 102, 120)):
            self.assertTrue(calibrated(n, misses))
            self.assertFalse(calibrated(n-1, misses))
        self.assertIsNone(choose([("low", 180, 0, 160, 0)]))
        self.assertIsNone(choose([("rare", 330, 0, 54, 0)]))
        recipes = [("rare", 330, 0, 54, 0), ("second", 250, 2, 120, 2),
                   ("third", 200, 0, 180, 0)]
        self.assertEqual(choose(recipes), "second")
        with self.assertRaises(ValueError):
            choose(recipes+recipes[:1])
        with self.assertRaises(ValueError):
            choose([("same", 250, 2, 120, 2)]*2)

    def test_gate_power_by_binomial_identity(self):
        # All 140 cases delivered, no errors. Each route needs >=61 exposures.
        exact = lower(140, .5, 79) - lower(140, .5, 60)
        self.assertAlmostEqual(gate_power(140, .5, .5, 0, 0), exact)


if __name__ == "__main__":
    unittest.main()
