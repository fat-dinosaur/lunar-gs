"""CPU-only, no camera, packet, real reference, prediction or pressure files."""
from fractions import Fraction as F
import json
import unittest

from .population import (METHODS, ORBITS, PAIRINGS, design, observations, references,
                         protocol_fields, validate_protocol)
from .score import decide, score, traditional_gate
from .strict import verify_exact
from .rehearsal import rehearse
from .synthetic import STEPS, fixture, boundary_fixture, with_pressure
from .pressure import channel_summary, horizontal_plan


class TestE020(unittest.TestCase):
    def test_protocol(self):
        p = protocol_fields()
        self.assertTrue(validate_protocol(p))
        self.assertEqual(len(PAIRINGS), 10)
        for key, value in (("orbits", list(reversed(ORBITS))), ("gain_gt_m", 0.),
                           ("methods", list(reversed(METHODS))), ("contrasts", p["contrasts"][:-1])):
            with self.assertRaises(ValueError):
                validate_protocol(dict(p, **{key: value}))

    def test_full_exact(self):
        rows, rec = fixture()
        trials, s, strata = score(rows, rec, True)
        self.assertEqual((len(trials), len(strata)), (13827, 1352))
        self.assertEqual(trials[0]["reference_mm"], 1000)
        self.assertEqual(trials[0]["gs_error_m"], .0625)
        self.assertEqual(len(s["secondary"]["flags"]), 6)
        self.assertTrue(s["secondary"]["all_pass"] and s["primary"]["passes"])
        self.assertEqual(len(s["additional"]), 3)
        self.assertEqual(s["crosscheck"]["comparisons"], 120)
        json.dumps(s, allow_nan=False)
        for kind in ("same", "cross"):
            expected = sum(abs(int(e.b[-1])-int(e.a[-1]))*e.weight for e in design()[-1]
                           if e.kind == kind)
            for field in ("disc", "point"):
                group = s["groups"][kind+"_"+field]
                for domain, a, b in PAIRINGS:
                    pair = group[domain]["pairs"][a+"_vs_"+b]["5"]
                    mult = F(STEPS[METHODS.index(a)]) - F(STEPS[METHODS.index(b)])
                    self.assertEqual(F(pair["exact"]["net_m"]), expected*mult)
                    self.assertEqual(pair["passes"], mult > 0)
                    self.assertEqual(pair["reverse_passes"], mult < 0)
                    self.assertEqual(len(pair["leave_one_m"]), 13)
                    self.assertEqual(pair["net_m"], pair["potential_low_m"])
                    self.assertEqual(pair["net_m"], pair["potential_high_m"])
                    self.assertEqual(pair["orbits"], 13)
        self.assertTrue(s["secondary"]["all_pass"] and not s["additional"]["traditional_vs_stereo"])

        channel = channel_summary(rows, rec)
        plan = horizontal_plan(with_pressure(rows), rec)
        self.assertEqual(len(channel["contrasts"]), 10)
        self.assertEqual(len(plan["contrasts"]), 10)
        for v in channel["contrasts"]:
            label = v["comparator"]+"_vs_"+v["candidate"]
            p = s["groups"]["same_disc"][v["mask"]]["pairs"][label]["5"]
            self.assertEqual(v["exact_gain_m"], p["exact"]["net_m"])
            self.assertEqual(len(v["one_bad_frame"]["records"][0]), 13)
            for h in [v["one_bad_frame"], *v["channel"].values()]:
                lo, hi = h["outer_m"]
                self.assertLessEqual(lo, p["net_m"])
                self.assertGreaterEqual(hi, p["net_m"])
        self.assertEqual(plan["radii"]["6"]["core"]["mass"], "1")
        self.assertFalse(plan["computed_displaced_bounds"])
        rows[0]["spots"][0]["pressure"]["3"]["nodes_full"] = 80
        with self.assertRaises(ValueError):
            horizontal_plan(rows, rec)

        self.assertFalse(s["traditional"]["all_pass"])
        s["primary"]["exact"]["net_m"] = "0"
        with self.assertRaisesRegex(ValueError, "strict rational"):
            verify_exact(rows, rec, s)

    def test_traditional_direction(self):
        rows, rec = fixture()
        for row in rows:
            for spot in row["spots"]:
                values = spot["common"]["disc_m"]
                values[6] = values[8]
                values[8] += spot["spot"]*.25
        _, s, _ = score(rows, rec, True)
        self.assertTrue(s["traditional"]["all_pass"])
        self.assertFalse(s["secondary"]["all_pass"])
        pairs = s["groups"]["same_disc"]["common"]["pairs"]
        self.assertFalse(traditional_gate(pairs, False)["all_pass"])
        for k, direction in s["traditional"]["directions"].items():
            field = "passes" if direction == "forward" else "reverse_passes"
            self.assertTrue(pairs[k]["5"][field])
            pairs[k]["5"][field] = False
            self.assertFalse(traditional_gate(pairs, True)["all_pass"])
            pairs[k]["5"][field] = True

    def test_rounding_counterexample(self):
        rows, records = boundary_fixture()
        _, s, _ = score(rows, records, False)
        v = s["primary"]
        self.assertEqual(F(v["exact"]["net_m"])-F(1, 100), F(3863, 7868689268941730611200))
        self.assertTrue(v["passes"] and v["binary64"]["decision_differs"])
        self.assertEqual(v["net_m"], .01)
        self.assertEqual(v["binary64"]["net_m"], .01)
        self.assertFalse(v["binary64"]["passes"])
        self.assertEqual(s["fp_comparison"]["prior_vs_gs"]["changed"], ["passes"])
        self.assertTrue(s["fp_comparison"]["prior_vs_gs"]["net_error_m"] < 0)
        self.assertFalse(s["secondary"]["all_pass"])

    def test_partial_and_signed(self):
        rows, rec = fixture()
        first = rows[0]["spots"]
        # First reference missing, next point not eligible, origin at the third spot.
        rec[0].update(relative_mm=None, reason="radius_missing")
        rec[1].update(relative_mm=None, reason="prediction_missing")
        for k in ("common", "fixed", "common6"):
            nulls = [None]*len(first[1][k]["point_m"])
            first[1][k].update(point_full=False, disc_full=False, point_m=nulls, disc_m=nulls, reason="empty")
        rec[2]["relative_mm"] = 0
        rec[3]["relative_mm"] = -233
        first[2]["common"].update(disc_full=False, disc_m=[None]*10, reason="edge")
        rec[-1].update(relative_mm=None, reason="radius_nonpositive")
        trials, s, _ = score(rows, rec, False)
        self.assertIsNone(trials[0]["reference_mm"])
        self.assertEqual(s["reference_reasons"]["valid"], 3371)
        d = s["groups"]["same_disc"]
        self.assertGreater(d["loss_to_common"]["available"], 0)
        self.assertGreater(d["common6"]["predicted"], d["common6"]["available"])
        self.assertLess(d["common6"]["coverage"], 1)
        self.assertEqual(s["groups"]["same_point"]["loss_to_common"]["predicted"], 0)
        # Independent Fraction oracle, no common integer lattice or signs shared.
        known = {r["local_id"]: r["relative_mm"] for r in rec}
        by = {p["key"]: p for r in rows for p in r["spots"]}
        total, avail = F(), F()
        for e in design()[-1]:
            if e.kind != "same" or known[e.a] is None or known[e.b] is None:
                continue
            a, b = (by[k]["common6"]["disc_m"] for k in (e.a, e.b))
            y = F(known[e.b]-known[e.a], 1000)
            left, right = [min(5, abs(F(b[j])-F(a[j])-y)) for j in (2, 3)]
            total += e.weight*(left-right)
            avail += e.weight
        self.assertEqual(F(s["primary"]["exact"]["net_m"]), total)
        self.assertEqual(F(s["primary"]["exact"]["coverage"]), avail)
        self.assertEqual(F(s["primary"]["exact"]["potential_low_m"]), total-5*(1-avail))
        check = rehearse(rows)
        self.assertEqual(check["all"]["same_disc"]["common"]["n"], d["common"]["predicted"])

    def test_empty_rehearsal(self):
        rows, rec = fixture(False)
        t, s, _ = score(rows, rec, True)
        self.assertTrue(all(e["reference_mm"] is e["prior_error_m"] is None for e in t))
        self.assertFalse(s["secondary"]["all_pass"] or s["primary"]["passes"])
        self.assertEqual(s["primary"]["potential_low_m"], -5.)
        self.assertEqual(s["primary"]["potential_high_m"], 5.)
        self.assertEqual(s["primary"]["orbits"], 0)
        for mode, groups in rehearse(rows).items():
            for key, masks in groups.items():
                for v in masks.values():
                    self.assertEqual(v, dict(n=0, coverage=0.))

    def test_strict_decision(self):
        w = [F(1, 26)]*13
        gains = [F(1, 1300)]*13
        self.assertFalse(decide(gains, w)["passes"])
        self.assertTrue(decide([x+F(1, 10**32) for x in gains], w)["passes"])
        self.assertFalse(decide([F(1, 100)]*13, [w[0]-F(1, 10**32), *w[1:]])["passes"])
        self.assertFalse(decide([F(1, 20)]+[F(0)]*12, w)["passes"])
        self.assertFalse(decide([F(0)]+[F(1, 100)]*12, [F(0)]+[F(1, 13)]*12)["passes"])
        self.assertTrue(decide([-F(1, 100)]*13, w)["reverse_passes"])
        with self.assertRaises(ValueError):
            decide(gains[:-1], w)

    def test_malformed(self):
        rows, rec = fixture()
        _, eligible, order, _ = observations(rows)
        for field, value in (("relative_mm", False), ("relative_mm", 1), ("reason", "bad")):
            with self.assertRaises(ValueError):
                references(order, eligible, [{**rec[0], field: value}, *rec[1:]])
        with self.assertRaises(ValueError):
            references(order, eligible, rec[::-1])
        with self.assertRaises(ValueError):
            references(order, eligible, [rec[0], dict(rec[1], relative_mm=-2**30),
                                         dict(rec[2], relative_mm=2**30), *rec[3:]])
        with self.assertRaises(ValueError):
            observations(rows[:-1])
        with self.assertRaises(ValueError):
            observations(rows[::-1])
        edge = rows[0]["same_edges"][0]
        edge["inv_weight"] += 1
        with self.assertRaises(ValueError):
            observations(rows)
        edge["inv_weight"] -= 1
        s = rows[0]["spots"][0]
        for bad in (True, None, float("inf"), float("nan")):
            s["fixed"]["point_m"][0] = bad
            with self.assertRaises(ValueError):
                observations(rows)
        s["fixed"]["point_m"][0] = 0.
        s["common6"].update(disc_m=[None]*6, disc_full=False, reason="missing")
        with self.assertRaises(ValueError):
            observations(rows)


if __name__ == "__main__":
    unittest.main()
