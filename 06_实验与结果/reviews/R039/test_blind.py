"""R039 arithmetic and adversarial checks. No solver, author summary or other directory."""
from fractions import Fraction as F
import csv
import io
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import blind as b
import check_tables as c

DIRECTORY = None


def fixture():
    tables = {"cases": {}, "pairs": {}, "phase_contrasts": {
        ("s", "0", "null", "plane"): dict(rms_125_875_m=".002", integer_shift_rms_m=".00001")}}
    for a in c.ANGLES:
        for m, rms in (("normalized", ".002"), ("gs", ".004")):
            tables["cases"]["s", a, "null", m, "zero", "plane"] = dict(centered_rms_m=rms)
            for init in c.STARTS:
                tables["cases"]["s", a, "pit", m, init, "pit"] = dict(mae_m=".3")
        for k, response in (("pit", ".50001"), ("weak", "-.099")):
            tables["pairs"]["s", a, k, "gs", "zero"] = dict(response=response)
    return tables


class Rules(unittest.TestCase):
    def test_h1_link_and_h4_equality(self):
        t = fixture()
        self.assertTrue(all(b.decisions(t, "s")[0].values()))
        t["cases"]["s", "90", "null", "gs", "zero", "plane"]["centered_rms_m"] = ".003"
        r = b.decisions(t, "s")[0]
        self.assertFalse(r["H1"] or r["H4"])
        self.assertTrue(r["H2"] and r["H3"])

    def test_h2_strict_no_max(self):
        t = fixture()
        p = t["phase_contrasts"]["s", "0", "null", "plane"]
        p.update(max_noninteger_rms_m="10", distinguishable="True")
        for x, y in [(".0001", "0"), (".002", ".0002")]:
            p.update(rms_125_875_m=x, integer_shift_rms_m=y)
            self.assertFalse(b.decisions(t, "s")[0]["H2"])

    def test_h3_both_sides(self):
        for k, response in [("weak", "-.1"), ("weak", ".1"), ("pit", ".5")]:
            t = fixture()
            t["pairs"]["s", "37", k, "gs", "zero"]["response"] = response
            self.assertFalse(b.decisions(t, "s")[0]["H3"])

    def test_h4_single_failure(self):
        t = fixture()
        t["cases"]["s", "37", "pit", "normalized", "minus", "pit"]["mae_m"] = ".30000001"
        q = b.decisions(t, "s")
        self.assertFalse(q[0]["H4"])
        diag = b.describe_h4([q])
        self.assertEqual(diag["by_direction"]["37"]["phases_only_here"], 1)
        self.assertEqual(diag["by_direction"]["0"]["remaining_joint_fail"], 1)
        self.assertEqual(diag["cells"]["37_minus"]["only_violation"], 1)

    def test_probability_and_family(self):
        # Fair coin distribution by repeated convolution, independent of the combination formula.
        mass = [1]
        for _ in range(96):
            mass = [x+y for x, y in zip(mass+[0], [0]+mass, strict=True)]
        for k in range(97):
            self.assertEqual(b.tail(96, k), F(sum(mass[k:]), sum(mass)))
        # Step-down stops when rank one fails even though later raw cutoffs can pass.
        result = b.holm(dict.fromkeys(b.TESTS, 59))
        self.assertFalse(any(d["reject"] for d in result.values()))
        self.assertEqual(len({d["adjusted_fraction"] for d in result.values()}), 1)
        self.assertEqual([d["minimum_count_at_rank"] for d in result.values()], [60,59,59,57])

    def test_simultaneous(self):
        self.assertEqual(b.cp_interval(96, 0), (0,0))
        a, z = b.cp_interval(96, 96)
        self.assertTrue(a**96 <= F(1,80) <= z**96)
        self.assertEqual(z-a, F(1, 2**60))
        for k in (1, 35, 60, 95):
            a, z = b.cp_interval(96, k)
            # Invert via lower-tail complement outside the production code.
            def upper(p):
                return 1-sum(math.comb(96,i)*p**i*(1-p)**(96-i) for i in range(k))
            self.assertTrue(upper(a) <= F(1,80) <= upper(z))

    def test_csv_rejects_bad_data(self):
        header = (c.SCENE+" "+c.HEADERS["physical"]).replace(" ", ",")+"\n"
        good = "1,0,null,0001,0002,0,0,0\n"
        with patch.object(Path, "is_symlink", return_value=False), patch.object(Path, "is_file", return_value=True):
            for rows in (good+good, good.replace(",0,0,0", ",nan,0,0"), good, good.replace("0,0,0", "0,0")):
                with patch.object(Path, "read_bytes", return_value=(header+rows).encode()):
                    with self.assertRaises(ValueError):
                        c.table(Path("virtual"), "physical")


class SevenTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if DIRECTORY is None:
            raise unittest.SkipTest("Supply CSV directory as a single positional argument")
        cls.seeds, cls.t, cls.report = c.load(DIRECTORY)

    def test_against_sealed(self):
        sealed = b.json.loads((b.ROOT/"result.json").read_text(encoding="utf-8"))
        self.assertEqual(sealed["checks"], self.report)
        # Recompute ballots in rational arithmetic, by scanning rows and accumulating failed seeds.
        failed = {key:set() for key in b.TESTS}
        cases = self.t["cases"]
        for k, gs in cases.items():
            seed, angle, kind, method, init, side = k
            if method != "gs":
                continue
            norm = cases[seed,angle,kind,"normalized",init,side]
            if kind == "null" and side == "plane" and init == "zero":
                if F(gs["centered_rms_m"]) <= F(norm["centered_rms_m"])+F(1,1000):
                    failed["H1"].add(seed)
            if kind == side == "pit" and F(norm["mae_m"]) > F(gs["mae_m"]):
                failed["H4"].add(seed)
        failed["H4"].update(failed["H1"])
        for (seed, _, kind, side), r in self.t["phase_contrasts"].items():
            if (kind,side) == ("null","plane") and F(r["rms_125_875_m"]) <= max(
                    F(1,10000), 10*F(r["integer_shift_rms_m"])):
                failed["H2"].add(seed)
        for (seed, _, kind, method, init), r in self.t["pairs"].items():
            if (method, init) != ("gs", "zero"):
                continue
            v = F(r["response"])
            if (kind == "weak" and v*v >= F(1,100)) or (kind == "pit" and 2*v <= 1):
                failed["H3"].add(seed)
        rows = list(csv.DictReader(io.StringIO((b.ROOT/"phase.csv").read_text(encoding="utf-8"))))
        for h, miss in failed.items():
            self.assertEqual(96-len(miss), sealed["hypotheses"][h]["success"])
            for seed, row in zip(self.seeds, rows, strict=True):
                self.assertEqual(row[h], str(int(seed not in miss)))

    def test_direction_diagnostics(self):
        # Descriptive only. These numbers do not enter any vote.
        sample = [b.decisions(self.t, s) for s in self.seeds]
        report = {field:float(max(abs(q[field+"0"]-q[field+"90"]) for _, _, q in sample))
                  for field in ("H1_difference_m_", "H3_strong_", "H3_weak_")}
        report["H4_zero_m"] = float(max(abs(d["0", "zero"]-d["90", "zero"]) for _, d, _ in sample))
        physical = self.t["physical"]
        for col in ("image_change_rms", "derivative_max"):
            report[col+"_ratio_minus_50"] = max(abs(c.f(physical[s, a, "pit"], col)
                / c.f(physical[s, a, "weak"], col)-50) for s in self.seeds for a in c.ANGLES)
        zero = [r for r in self.t["cases"].values()
                if (r["method"], r["init"], r["kind"]) == ("normalized", "zero", "null")]
        self.assertEqual(len(zero), 576)
        report["normalized_null_zero_unchanged"] = sum(
            r["prediction_sha256"] == r["init_sha256"] for r in zero)
        print("Diagnostics", b.json.dumps(report, sort_keys=True))

    def test_mutated_rows(self):
        t = self.t
        arrays, files, _ = c.registry()
        ids = {r["init"]:r["init_sha256"] for r in t["cases"].values()}
        case = next(iter(t["cases"].values()))
        with patch.dict(case, flat_id=case["pit_id"]):
            with self.assertRaises(ValueError):
                c.align(t, arrays, files)
        pair = next(q for q in t["pairs"].values() if q["kind"] == "null")
        with patch.dict(pair, response="0.25"):
            with self.assertRaises(ValueError):
                c.pair_check(t, self.report["zero_predictor_truth"], c.Checks())
        base = next(q for q in t["phase_cases"].values() if q["phase"] == "0.5")
        with patch.dict(base, true_center_m="4"):
            with self.assertRaises(ValueError):
                c.truth_check(t, ids, c.Checks())
        contrast = next(iter(t["phase_contrasts"].values()))
        with patch.dict(contrast, rms_125_875_m="20"):
            with self.assertRaises(ValueError):
                c.repeats(t, c.Checks())


if __name__ == "__main__":
    if len(sys.argv) == 2:
        DIRECTORY = Path(sys.argv.pop())
    unittest.main(verbosity=2)
