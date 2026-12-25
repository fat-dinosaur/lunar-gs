"""Independent hand checks, finite enumeration, and synthetic invariants for R016."""
from collections import Counter
from itertools import combinations, product
import json
import math
from pathlib import Path
import unittest

from examples import cases, displacement, render, synthetic
from score import Reading as R, bounds, compare, e007_plan, horizontal, index, three_way


KW = dict(cap_m=10, penalty_m=5)
FAIL = R(None, "shadow")
NOREF = R(None, "no_reference")


def example(name, **kwargs):
    return compare(*synthetic(dict(cases())[name]), **(KW | kwargs))


class ReviewTests(unittest.TestCase):
    def interval(self, actual, expected):
        for a, e in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, e, places=11)

    def test_frame_ids_only(self):
        plan = e007_plan()
        self.assertEqual(len(plan), 154)
        self.assertEqual(Counter(k[0] for k in plan),
                         {"20080312": 53, "20080326": 48, "20080629": 53})
        for p, first, last in (("20080312", 47475, 47527), ("20080326", 16923, 16970),
                               ("20080629", 70366, 70418)):
            self.assertEqual([k[1] for k in plan if k[0] == p], list(range(first, last+1)))
        self.assertEqual(e007_plan(dict(reversed(plan.items()))), plan)
        plan.popitem()
        with self.assertRaises(ValueError):
            e007_plan(plan)

    def test_no_trim_or_duplicates(self):
        key = ("A", 1)
        z = {key: R(0)}
        plan = {key: "unknown"}
        for bad in [{}, {**z, ("A", 2): FAIL}, {("A", True): FAIL}, {key: None}]:
            with self.assertRaises(ValueError):
                compare(plan, z, z, bad, **KW)
        for bad_plan in ({}, {key: ""}, {key: 7}, {(" A", 1): "lit"}):
            with self.assertRaises(ValueError):
                compare(bad_plan, z, z, z, **KW)
        with self.assertRaises(ValueError):
            index([(key, R(2)), (key, R(2))])
        self.assertEqual(index([(key, R(0))]), z)

    def test_invalid_readings_and_parameters(self):
        for x in (True, float("nan"), float("inf"), -float("inf"), None, "1"):
            with self.assertRaises(ValueError):
                R(x)
        for args in ((0, "failed"), (None, ""), (None, "lost", 1), (1, "ok", -1),
                     (1, "ok", math.inf), (1.e308, "ok", 1.e308)):
            with self.assertRaises(ValueError):
                R(*args)
        with self.assertRaises(ValueError):
            bounds(R(0), R(1, radius_m=.1), R(2), **KW)
        with self.assertRaises(ValueError):
            bounds(R(-1.e308), R(1.e308), R(1), **KW)
        for cap, cost in [(0, 1), (1, 0), (1, 2), (math.inf, 1), (2, True), (2, math.nan)]:
            with self.assertRaises(ValueError):
                bounds(R(0), R(2), FAIL, cap_m=cap, penalty_m=cost)
        for k in (True, -1, .5):
            with self.assertRaises(ValueError):
                example("gross", k_per_pass=k)

    def test_missing_and_measured_zero_differ(self):
        q = bounds(R(2), R(0), FAIL, **KW)
        self.interval(q["latent"]["gain_m"], (-8, 2))
        self.interval(q["service"]["gain_m"], (-3, -3))
        q = example("both_fail")["equal_pass"]
        self.interval(q["latent"]["gain_m"], (-10, 10))
        self.interval(q["service"]["gain_m"], (0, 0))
        self.interval(q["service"]["candidate_m"], (5, 5))
        self.assertIsNone(q["raw"]["candidate"]["mae_m"])
        self.assertEqual(q["statuses"]["base"], {"unsupported": 1})

    def test_missing_reference_not_independent(self):
        q = example("no_ref")["equal_pass"]
        self.interval(q["service"]["gain_m"], (-.4, .4))
        self.interval(q["service"]["base_m"], (0, 10))
        self.assertEqual(q["joint"]["no_ref"]["both"]["n"], 1)
        for b, c, width in [(2, 2, 0), (2, 100, 10), (-1, 1, 2)]:
            self.interval(bounds(NOREF, R(b), R(c), **KW)["latent"]["gain_m"], (-width, width))
        q = bounds(NOREF, R(9), FAIL, cap_m=10, penalty_m=3)
        self.interval(q["service"]["gain_m"], (-3, 7))

    def test_shared_reference_interior_extrema(self):
        q = bounds(R(4, radius_m=4), R(3), R(5), cap_m=1, penalty_m=1)
        # Both interval ends have zero gain. The two interior predictions attain +/-1.
        self.interval(q["service"]["gain_m"], (-1, 1))
        # Independent enumeration on quarter units contains every knot for these integers.
        for b, c, centre, rad, cap in product((-4, 0, 2), (-2, 1, 3), (-1, 2), (0, 1, 4), (1, 3)):
            errors = [(min(abs(b-i/4), cap), min(abs(c-i/4), cap))
                      for i in range(4*(centre-rad), 4*(centre+rad)+1)]
            out = bounds(R(centre, radius_m=rad), R(b), R(c), cap_m=cap, penalty_m=1)
            for field, seq in (("base_m", [x for x, _ in errors]),
                               ("candidate_m", [y for _, y in errors]),
                               ("gain_m", [x-y for x, y in errors])):
                self.interval(out["latent"][field], (min(seq), max(seq)))

    def test_vertical_half_width_not_lost_to_datum(self):
        for datum in (0, 100, 1.e16):
            q = bounds(R(datum, radius_m=.5), R(datum), R(datum+2), **KW)
            self.interval(q["latent"]["gain_m"], (-2, -1))
            self.interval(q["latent"]["base_m"], (0, .5))
            self.interval(q["latent"]["candidate_m"], (1.5, 2.5))

    def test_shadow_selection_penalty_and_decomposition(self):
        result = example("shadow")
        q = result["equal_pass"]
        self.assertAlmostEqual(q["raw"]["common_gain_m"], 1)
        self.assertAlmostEqual(q["coverage"]["candidate"], .6)
        self.interval(q["latent"]["gain_m"], (-2.6, 1.4))
        self.interval(q["service"]["gain_m"], (-.6, -.6))
        self.assertAlmostEqual(q["penalty_slope"], -.4)
        self.interval(q["penalty_roots_m"], (3.5, 3.5))
        self.interval(example("shadow", penalty_m=3.5)["equal_pass"]["service"]["gain_m"], (0, 0))
        self.interval(result["strata"]["dark"]["contribution_m"]["service"], (-1.2, -1.2))
        self.assertIsNone(result["omit_pass"]["A"])

    def test_penalty_crossings_with_incomplete_reference(self):
        rows = [("A", "lit", 4, None, True), ("A", "lit", 2, 3, False)]
        q = compare(*synthetic(rows), **KW)["equal_pass"]
        self.interval(q["penalty_roots_m"], (3, 5))
        q = compare(*synthetic([("A", "lit", 22, None, True)]), **KW)["equal_pass"]
        self.interval(q["penalty_roots_m"], (10, 10))
        self.assertEqual(example("tail")["equal_pass"]["penalty_roots_m"], (None, None))

    def test_missing_whole_pass(self):
        report = example("lost_pass")
        q = report["equal_pass"]
        self.assertIsNone(q["strict_common_gain_m"])
        self.assertAlmostEqual(q["raw"]["common_gain_m"], 1)
        self.interval(q["service"]["gain_m"], (-1/3, -1/3))
        self.interval(q["latent"]["gain_m"], (-2, 4/3))
        self.interval(report["omit_pass"]["B"]["service"]["gain_m"], (1, 1))
        self.assertIsNone(report["by_pass"]["B"]["raw"]["common_gain_m"])
        self.assertEqual(q["joint"]["with_ref"]["base_only"]["n"], 1)

    def test_weight_reversal(self):
        report = example("weights")
        self.interval(report["equal_pass"]["service"]["gain_m"], (-.1/3, -.1/3))
        self.interval(report["pooled"]["service"]["gain_m"], (5.2/154, 5.2/154))
        self.interval(report["omit_pass"]["A"]["service"]["gain_m"], (-.55, -.55))
        self.interval(report["omit_pass"]["B"]["service"]["gain_m"], (1, 1))

    def test_tail_is_still_visible(self):
        q = example("tail")["equal_pass"]
        self.assertAlmostEqual(q["raw"]["common_gain_m"], -8.9)
        self.assertEqual(q["raw"]["candidate"]["p90_abs_m"], 1)
        self.assertEqual(q["raw"]["candidate"]["max_abs_m"], 100)
        self.assertEqual(q["raw"]["above_cap"]["ec"], 1)
        self.interval(q["service"]["gain_m"], (.1, .1))

    def test_complete_joint_and_strata_masses(self):
        rows = [("A", "lit", b, c, r) for b, c, r in product((None, -1), (None, 2), (False, True))]
        rows += [("B", "dark", -5, 0, True), ("C", "unknown", None, 6, False)]
        report = compare(*synthetic(rows), **KW)
        q = report["equal_pass"]
        self.assertAlmostEqual(q["coverage"]["base"], .5)
        self.assertAlmostEqual(q["raw"]["base"]["bias_m"], -4.2)
        self.assertAlmostEqual(q["raw"]["common_gain_m"], 13/3)
        self.assertIsNone(q["strict_common_gain_m"])
        self.assertEqual(report["strata"]["lit"]["by_pass"]["B"], dict(n=0, summary=None))
        cells = [cell for row in q["joint"].values() for cell in row.values()]
        self.assertEqual(sum(c["n"] for c in cells), 10)
        self.assertAlmostEqual(sum(c["mass"] for c in cells), 1)
        for t in ("latent", "service"):
            self.interval([sum(s["contribution_m"][t][j] for s in report["strata"].values())
                           for j in (0, 1)], q[t]["gain_m"])
        self.assertEqual(len(report["ledger"]), 10)
        json.dumps(report, allow_nan=False)

    def test_k_gross_by_exhaustive_assignments(self):
        # Uncertain reference lies at -1, 0 or 1. Allow <=k arbitrary changes per pass.
        # All relevant shared-reference extrema are attained on this integer grid.
        plan, ref, base, cand = synthetic([("X", "lit", 6, 0, True), ("X", "lit", -1, 2, True),
                                           ("X", "lit", 1, None, True), ("X", "lit", 1, 3, True)])
        ref[("X", 2)] = R(100, radius_m=1)
        residuals = [(6, 0), (-1, 2), (1, None), (1, 3)]
        for k in (0, 1, 2, 7):
            q = compare(plan, ref, base, cand, **KW, k_per_pass=k)["equal_pass"]
            for target in ("service", "latent"):
                all_lo, all_hi = [], []
                for n in range(min(k, 4)+1):
                    for bad in combinations(range(4), n):
                        lo, hi = 0, 0
                        for i, (b, c) in enumerate(residuals):
                            ys = range(-12, 19) if i in bad else ([-1, 0, 1] if i == 1 else [0])
                            missing = [5] if target == "service" else [0, 10]
                            values = [min(abs(b-y), 10)-loss for y in ys
                                      for loss in (missing if c is None else [min(abs(c-y), 10)])]
                            lo += min(values)/4
                            hi += max(values)/4
                        all_lo.append(lo)
                        all_hi.append(hi)
                self.interval(q["contaminated_gain_m"][target], (min(all_lo), max(all_hi)))
        gross = example("gross", k_per_pass=1)["equal_pass"]
        self.interval(gross["contaminated_gain_m"]["service"], (-8/3, 2))

    def test_k_is_per_pass_and_symmetric(self):
        args = synthetic([("A", "lit", 5, 0, True), ("B", "lit", 3, 0, True),
                          ("B", "lit", 8, 2, True)])
        plan, ref, b, c = args
        forward = compare(*args, k_per_pass=1, **KW)
        reverse = compare(plan, ref, c, b, k_per_pass=1, **KW)
        for agg, expected in (("equal_pass", (-3.25, 4.75)), ("pooled", (-8/3, 14/3))):
            gain = forward[agg]["contaminated_gain_m"]["latent"]
            self.interval(gain, expected)
            self.interval(reverse[agg]["contaminated_gain_m"]["latent"], (-gain[1], -gain[0]))

    def test_shifts_shared_and_failed(self):
        h = displacement()
        self.interval(h["global_gain_m"]["latent"], (0, 0))
        self.interval(h["per_pass_gain_m"]["latent"], (-2, 2))
        plan, ref, b, c = synthetic([("A", "lit", 2, 1, True)])
        bad = dict.fromkeys(c, FAIL)
        q = horizontal(plan, ref, {"centre": (b, c), "edge": (b, bad)}, **KW)
        self.interval(q["global_gain_m"]["latent"], (-8, 2))
        self.interval(q["global_gain_m"]["service"], (-3, 1))
        self.assertEqual(q["scenarios"]["edge"]["equal_pass"]["coverage"]["candidate"], 0)
        for invalid in ({}, {"edge": (b, {})}):
            with self.assertRaises(ValueError):
                horizontal(plan, ref, invalid, **KW)

    def test_three_way_joint_diagnostic(self):
        rows = [("A", "lit", 2, 1, True), ("B", "dark", 3, None, True),
                ("B", "dark", None, 2, False)]
        plan, ref, b, c = synthetic(rows)
        s = dict.fromkeys(plan, R(105))
        report = three_way(plan, ref, s, b, c, **KW)
        joint = report["equal_pass"]["joint"]
        self.assertEqual(len(joint), 16)
        self.assertEqual(joint["1111"], dict(n=1, mass=.5))
        self.assertEqual(joint["1110"], dict(n=1, mass=.25))
        self.assertEqual(joint["0101"], dict(n=1, mass=.25))
        self.assertEqual(report["equal_pass"]["common_mae_m"], {"S": 5, "N": 2, "G": 1})
        self.assertIsNone(report["by_pass"]["B"]["common_mae_m"]["S"])
        self.assertEqual(report["comparisons"]["G_vs_N"], compare(plan, ref, b, c, **KW))
        json.dumps(report, allow_nan=False)

    def test_examples_exact(self):
        self.assertEqual(Path(__file__).with_name("examples.csv").read_bytes(), render().encode())


if __name__ == "__main__":
    unittest.main()
