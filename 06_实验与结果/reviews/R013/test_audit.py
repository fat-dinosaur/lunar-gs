"""R013 acceptance tests. Exclusively synthetic numbers, no scene or estimator imports."""
import ast
from collections import defaultdict
from contextlib import redirect_stdout
import csv
from fractions import Fraction as Q
from io import StringIO
from itertools import product
import json
from math import comb, nextafter, inf
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest

import audit as a
import inference as f


def author_functions():
    """Isolated oracle only for tests. No imports or module-level code from the repository."""
    path = a.REV+":05_算法代码/src/lunargs/score_cohort.py"
    raw = subprocess.check_output(["git", "show", path], cwd=Path(__file__).resolve().parent)
    names = {"losses", "errors", "scan", "describe", "describe_cells", "assess", "holm",
             "bootstrap", "compare", "summarize"}
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError("frozen oracle interface changed")
    cohort = SimpleNamespace(
        plan=lambda cfg, role: [SimpleNamespace(seed=s) for s in (3, 9)],
        indices=lambda cfg: list(product((8, 12), ("fixed", "changed"), "PMF")))
    env = dict(np=np, binomtest=binomtest, defaultdict=defaultdict, cohort=cohort,
               PARTS=f.TERMS, WORLDS="PMF")
    exec(compile(ast.Module(nodes, type_ignores=[]), "<fixed scoring functions>", "exec"), env)
    return env


def config():
    return dict(n=64, gsd_m=.5, margin_px=8, stereo=dict(min_m=-3, max_m=3, step_m=.1),
                methods=list(a.METHODS), half_angles_deg=[4, 16], diameter_m=[8, 12],
                lights={"fixed": [0, 0], "changed": [4, 8]},
                primary=dict(candidate="curvature", family_m={k: float(v) for k, v in f.LIMITS.items()},
                             max_added_component_m=.025, max_added_cell_m=.250,
                             failure_cap_m=2, alpha=.05, null_rate=.5,
                             bootstrap_seed=601208, bootstrap_draws=20000))


def record(s, c, method, errors, bad=""):
    angle, d, light = c
    row = dict(case=f"s{s}_a{angle}_{d}_{light[0]}_{method}", seed=s, half_angle_deg=angle,
               diameter_m=d, light=light, method=method, ref_P=.8, ref_M=.05)
    for world, e in zip("PMF", errors):
        row["n_"+world] = 2304-int(world in bad)
        row["edge_"+world] = 0
        row["e_"+world] = None if world in bad else float(e)
        row["mae_"+world] = None if world in bad else .2
    row["status"] = bad or "ok"
    row["R"] = None if bad else max(0., *errors)-min(0., *errors)
    return row


def printed(row):
    return {k: "" if v is None else format(v, ".12g") if type(v) is float else str(v)
            for k, v in row.items()}


def encode(rows):
    out = StringIO()
    w = csv.DictWriter(out, fieldnames=a.HEADER, lineterminator="\n")
    w.writeheader()
    w.writerows(printed(r) for r in rows)
    return out.getvalue().encode()


def fixture():
    # Two development labels merely provide reserved identifiers. No development data.
    rows = []
    for s, c, m in product((3, 9), a.CELLS, a.METHODS):
        p = (.16 if m == "curvature" else .43)+.001*s+.0001*c[0]
        if m == "pyramid":
            p += 2.2
        if m == "slope_half":
            p = .15
        bad = "F" if m == "anchor" and s == 3 and c == a.CELLS[0] else ""
        rows.append(record(s, c, m, (p, -.08, .04), bad))
    return rows


def cell(e, bad=""):
    row = record(3, a.CELLS[0], "robust", e, bad)
    return a.atom(printed(row), (Q(".8"), Q(".05")))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = author_functions()

    def test_metadata_only(self):
        self.assertEqual(len(a.roster("evaluation")), 128)
        self.assertEqual(a.roster("development"), (3, 9))

    def test_norm_and_common_mode(self):
        for e in product((-.4, -.1, 0., .1, .4), repeat=3):
            values = a.metrics(tuple(Q(str(v)) for v in e))
            np.testing.assert_allclose(list(map(float, values)), self.oracle["losses"](e), atol=1e-15)
        self.assertEqual(a.metrics((.5, .5, .5)), (.5, .5, .5, 0, 0, 0))
        self.assertEqual(max(a.metrics((.5, -.5, 0))), 1)
        self.assertEqual((.75+.5)-(.25+.5), .75-.25)

    def test_holm_exact_all_ranks_and_stopping(self):
        self.assertEqual(f.critical(), (78, 77, 76, 74))
        for k in range(129):
            self.assertEqual(f.tails(128)[k], Q(sum(comb(128, j) for j in range(k, 129)), 2**128))
        for wins, expected in (((78, 77, 76, 74), 4), ((77, 77, 76, 74), 0),
                               ((78, 76, 76, 74), 1), ((78, 78, 75, 74), 2),
                               ((78, 77, 76, 73), 3), ((128, 128, 128, 128), 4)):
            actual = f.holm(dict(zip(f.LIMITS, wins)))
            self.assertEqual(sum(v["passed"] for v in actual.values()), expected)
            oracle = self.oracle["holm"]({k: v["p"] for k, v in actual.items()}, .05)
            for key, v in actual.items():
                self.assertEqual(oracle[key]["passed"], v["passed"])
                self.assertAlmostEqual(oracle[key]["adjusted_p"], v["adjusted_p"])
        self.assertTrue(a.compare({"p": 2.**-128}, {"p": 0.}))
        self.assertTrue(a.compare({"passed": True}, {"passed": 1}))

    def test_protection_and_cell_cancel(self):
        # In one condition P deteriorates by 0.6 while R is unchanged.
        b = [cell((0., .6, 0.))]+[cell((.7, 0., 0.))]*7
        c = [cell((.6, 0., 0.))]+[cell((.3, 0., 0.))]*7
        v = a.block(b, c, Q(".05"))
        self.assertTrue(v["win"])
        self.assertEqual(v["max_single_increase_m"], .6)
        # R improves, but M worsens beyond the mean protection.
        v = a.block([cell((.8, 0., 0.))]*8, [cell((.5, .2, 0.))]*8, Q(".05"))
        self.assertTrue(v["gain"] and v["cell"] and not v["protected"] and not v["win"])
        # The worst cell alone vetoes this block.
        v = a.block([cell((.7, 0., 0.))]*8,
                    [cell((1., 0., 0.))]+[cell((.3, 0., 0.))]*7, Q(".05"))
        self.assertTrue(v["gain"] and v["protected"] and not v["cell"] and not v["win"])

    def test_all_six_averages_can_worsen(self):
        b = [(.4, 0, 0), (0, .4, 0), (0, 0, .4), (.4, .4, .4)]*2
        c = [(.28, .28, 0)]*3+[(.28, 0, .28)]*3+[(0, .42, .42)]*2
        result = a.block(list(map(cell, b)), list(map(cell, c)), Q(".05"))
        self.assertTrue(result["win"] and result["low"])
        self.assertEqual(result["parts"], [.01]*6)
        self.assertEqual(result["delta"], -.085)
        def sample(x):
            return dict(e_P=x[0], e_M=x[1], e_F=x[2], R=max(x), status="ok")
        self.assertTrue(self.oracle["assess"](config()["primary"], list(map(sample, b)),
                                               list(map(sample, c)), .05)["win"])

    def test_holm_does_not_control_mean_harm(self):
        wins = dict.fromkeys(f.LIMITS, 78)
        self.assertTrue(all(v["passed"] for v in f.holm(wins).values()))
        self.assertGreater((50*.50-78*.06)/128, .15)

    def test_threshold_rounding(self):
        for b, c, flip in [([(.15, 0., 0.)]*8, [(.10, 0., 0.)]*8, "gain"),
                           ([(.6, .3, 0.)]*8, [(.5, .325, 0.)]*8, "M"),
                           ([(.3, 0., 0.)]+[(.7, 0., 0.)]*7,
                            [(.55, 0., 0.)]+[(.4, 0., 0.)]*7, "cell")]:
            v = a.block(list(map(cell, b)), list(map(cell, c)), Q(".05"))
            self.assertTrue(v["win"] and v["review"] and v["high"] and not v["low"])
            self.assertIn(flip, v["float_flips"])
            sample = lambda e: dict(e_P=e[0], e_M=e[1], e_F=e[2], status="ok", R=max(e))
            ref = self.oracle["assess"](config()["primary"], list(map(sample, b)),
                                          list(map(sample, c)), .05)
            self.assertEqual(ref["win"], v["float_win"])
        before = [record(3, a.CELLS[0], "robust", (x, 0., 0.)) for x in (.15, nextafter(.15, inf))]
        self.assertEqual(printed(before[0]), printed(before[1]))
        self.assertFalse(.15-.1 >= .05)
        self.assertTrue(nextafter(.15, inf)-.1 >= .05)

    def test_failure_cap_is_not_primary(self):
        good = [cell((.2, .1, 0.))]*8
        missing = [cell((.3, 0., 0.), "M")]+[cell((2.2, 0., 0.))]*7
        r = a.block(missing, good, Q(".05"))
        self.assertFalse(r["complete"] or r["win"])
        self.assertEqual(r["capped"], -1.8)
        r = a.block([cell((2.8, 0., 0.))]*8, [cell((2.3, 0., 0.))]*8, Q(".05"))
        self.assertTrue(r["win"])
        self.assertEqual(r["capped"], 0.)
        self.assertEqual(r["delta"], -.5)

    def test_bad_csv(self):
        rows = fixture()
        for trial in (rows[1:], rows+[rows[0]], [rows[0], *rows[:-1]]):
            with self.assertRaises(ValueError):
                a.parse(encode(trial), (3, 9))
        for bad in (dict(seed=42), dict(case="wrong"), dict(status="P"), dict(n_P=2303),
                    dict(edge_M=2305), dict(e_P="nan"), dict(R=0.), dict(mae_F=-1.),
                    dict(e_F=7.), dict(ref_M=.06), dict(light="change")):
            with self.assertRaises(ValueError):
                a.parse(encode([{**rows[0], **bad}, *rows[1:]]), (3, 9))
        with self.assertRaises(ValueError):
            a.parse(encode(rows).replace(b"edge_M", b"edge_P", 1), (3, 9))

    def test_independent_summary_vs_isolated_oracle(self):
        rows = fixture()
        report = a.rebuild(encode(rows[::-1]), "development")
        self.assertFalse(report["needs_precision"])
        expected = self.oracle["summarize"](config(), rows, "development")
        self.assertEqual(a.compare(report["summary"], expected), [])
        self.assertEqual(report["summary"]["comparisons"]["robust"]["wins"], 2)
        self.assertEqual(report["summary"]["comparisons"]["anchor"]["incomplete"], [3])
        self.assertEqual(report["summary"]["methods"]["anchor"]["signed_P"]["n"], 16)
        self.assertEqual(report["summary"]["methods"]["anchor"]["absolute"]["P"]["n"], 15)
        self.assertEqual(report["summary"]["n_rows"], 128)

    def test_scan_support_with_number_stubs_only(self):
        # No model, terrain or production scorer entry point. Two marked test
        # coordinates stand in for the ring and floor. The rest exercise validity.
        rim = np.zeros((64, 64), bool)
        floor = rim.copy()
        rim[16, 16], floor[20, 20] = True, True
        def ground(w):
            return rim.astype(float)*(.8 if w == "P" else .05)
        stub = SimpleNamespace(regions=lambda: (rim, floor), ground=ground,
                               measure=lambda z, _: z[16, 16]-z[20, 20])
        fake = SimpleNamespace(Terrain=SimpleNamespace(make=lambda *args, **kw: stub))
        fields = {m: np.zeros((12, 64, 64), dtype=float) for m in a.METHODS}
        fields["robust"][0, 8, 8] = 3.
        fields["robust"][0, 8, 9] = -3.
        fields["robust"][0, 8, 10] = 2.949999995
        fields["curvature"][:, 7, 8] = np.nan
        fields["anchor"][0, 55, 55] = nextafter(3., inf)
        fields["anchor"][1, 8, 8] = np.nan
        fields["anchor"][2, 20, 20] = -inf
        with patch.dict(self.oracle, terrain=fake):
            rows = list(self.oracle["scan"](config(), SimpleNamespace(
                key="s3_a4", angle=4, seed=3), fields))
        self.assertEqual(len(rows), 32)
        self.assertEqual(tuple(rows[0]), a.HEADER)
        self.assertEqual(rows[0]["n_P"], 2304)
        self.assertEqual(rows[0]["edge_P"], 3)  # extra 1e-8 in the diagnostic only
        failed = [x for x in rows if x["status"] != "ok"]
        self.assertEqual([x["status"] for x in failed], ["PMF"])
        self.assertEqual(failed[0]["method"], "anchor")
        self.assertEqual(failed[0]["n_P"], 2303)
        self.assertIsNone(failed[0]["R"])

    def test_near_threshold_interval_and_empty_group(self):
        rows = []
        for s, c, m in product((3, 9), a.CELLS, a.METHODS):
            p = .10 if m == "curvature" else .15
            rows.append(record(s, c, m, (p, 0., 0.), "F" if m == "uniform" else ""))
        result = a.rebuild(encode(rows), "development")
        self.assertTrue(result["needs_precision"])
        r = result["bounds"]["robust"]
        self.assertEqual((r["low"], r["high"], r["replay"]), (0, 2, 0))
        self.assertEqual(result["summary"]["methods"]["uniform"]["R"]["n"], 0)
        self.assertEqual(result["summary"]["methods"]["uniform"]["capped_R"]["mean"], 2)

    def test_full_size_synthetic_acceptance(self):
        # Invented IDs deliberately outside the protocol range. Pure scalar ledger.
        seeds = tuple(range(7000, 7128))
        target = dict(zip(f.LIMITS, (78, 77, 76, 74)))
        rows = []
        for i, s in enumerate(seeds):
            for c, method in product(a.CELLS, a.METHODS):
                e = .31 if i < target.get(method, 0) else .20
                rows.append(record(s, c, method, (e, .05, .05)))
        with patch.object(a, "roster", return_value=seeds):
            ours = a.rebuild(encode(rows), "evaluation")
        jobs = [SimpleNamespace(seed=s) for s in seeds]
        with patch.object(self.oracle["cohort"], "plan", return_value=jobs):
            other = self.oracle["summarize"](config(), rows, "evaluation")
        self.assertEqual(ours["summary"]["n_rows"], 8192)
        self.assertFalse(ours["needs_precision"])
        self.assertTrue(ours["summary"]["passed_all"])
        self.assertEqual({k: v["wins"] for k, v in ours["summary"]["comparisons"].items()},
                         target)
        self.assertEqual(a.compare(ours["summary"], other), [])

    def test_cli_in_memory_no_user_files(self):
        raw = encode(fixture())
        with patch.object(Path, "read_bytes", return_value=raw), redirect_stdout(StringIO()) as buf:
            self.assertEqual(a.run(["rebuild", "--trials", "synthetic", "--split", "development"]), 0)
        report = json.loads(buf.getvalue())
        with patch.object(a, "read_strict", side_effect=[report, report["summary"]]), redirect_stdout(StringIO()):
            self.assertEqual(a.run(["compare", "--report", "synthetic", "--summary", "other"]), 0)

    def test_bootstrap_order_and_degenerate(self):
        for n in (0, 1, 2, 127, 128):
            data = [float((i*7)%17)/33 for i in range(n)]
            expected = self.oracle["bootstrap"](data, config()["primary"])
            self.assertFalse(a.compare(f.bootstrap(data), expected))

    def test_power_models(self):
        self.assertEqual(f.power(Q(1))[-3:], (1, 1, 1))
        p = f.power(Q(1, 2))
        self.assertLess(p[-1], .05)
        self.assertTrue(p[4] <= p[6] <= p[5])
        self.assertEqual(f.design_table(), Path(__file__).with_name("power.csv").read_text(encoding="utf8"))
