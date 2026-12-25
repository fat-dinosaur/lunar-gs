"""Unit and replay checks. No reference file or author module is opened."""
import csv
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

import blind as b


def edge(a, c, orbit=1, site="u", frame=1, sector=0):
    return b.Edge("same", orbit, site, (frame, frame), sector, a, c)


class Arithmetic(unittest.TestCase):
    def test_unbalanced(self):
        edges = [
            edge("a", "b"), edge("a", "c"), edge("a", "d", sector=1),
            edge("e", "f", frame=2), edge("g", "h", site="v"),
            edge("x", "y", orbit=2, site="w")
        ]
        self.assertEqual(list(b.allocate(edges).values()),
                         [F(1, 32), F(1, 32), F(1, 16), F(1, 8), F(1, 4), F(1, 2)])
        with self.assertRaises(ValueError):
            b.allocate(edges + [edges[0]])

    def test_sign_and_missing(self):
        # Two known predictions. A=(0,...,0), B=(4,...,1,...). Truth = 1.5 m.
        e = edge("a", "b")
        mm = {"a": -180, "b": 1320}
        self.assertEqual(b.reference(e, mm), 1.5)
        v = (4, 0, 0, 1, 0, 0)
        r = b.Line(e, F(1, 4), v, (3, 1, 1, 0, 1, 1), 1.5, "", ("", ""))
        x = b.metrics([r], 0, True, False)
        self.assertEqual((x["mae_orig_m"], x["mean_error_cond_m"]), (0.625, 2.5))
        self.assertEqual((x["G_orig_m"], x["G_cond_m"]), (0.5, 2))
        self.assertEqual((x["D_cond_m"], x["T_cond_m"], x["between"]), (3, 2, 1))
        self.assertIsNone(x["full_scope_gain_m"])
        self.assertEqual(b.metrics([r], b.G, True, False)["mean_error_cond_m"], -.5)
        self.assertEqual(b.metrics([replace(r, y=4)], 0, True, True)["between"], 0)
        self.assertEqual(b.metrics([replace(r, y=4)], 0, True, True)["full_scope_gain_m"], -3)
        self.assertEqual(b.intervals(r, 0, 1), (.5,) * 4)
        missing = replace(r, y=None)
        self.assertEqual(b.intervals(missing, 0, 5), (-3, 3, -3, 3))
        self.assertEqual(b.intervals(missing, 0, 1), (-1, 1, -1, 1))
        self.assertEqual(b.intervals(replace(r, pred=None), 0, 5), (0, 0, -5, 5))
        for y in range(-20, 20):
            lo, hi, _, _ = b.intervals(missing, 0, 5)
            val = b.intervals(replace(r, y=y), 0, 5)[0]
            self.assertTrue(lo <= val <= hi)
        self.assertIsNone(b.metrics([], 0, True, False)["G_over_T"])

    def test_invalid(self):
        for data in (b'{"x":1,"x":2}', b'[NaN]', b'[1e9999]', b'[-Infinity]'):
            with self.assertRaises(ValueError):
                b.decode(data)
        row = {"fixed": dict(point_full=True, disc_full=True, disc_m=[1] * 6)}
        self.assertEqual(b.vector(row, "fixed_disc", True), (1,) * 6)
        for bad in [None, True, float("nan")]:
            row["fixed"]["disc_m"][2] = bad
            with self.assertRaises(ValueError):
                b.vector(row, "fixed_disc", True)
        row["fixed"]["disc_full"] = False
        with self.assertRaises(ValueError):
            b.vector(row, "fixed_disc", True)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = b.bundle()
        cls.sheet = b.artificial(cls.pack, "pattern")
        cls.pattern = b.parse_sheet(cls.pack, cls.sheet)

    def test_artifacts(self):
        q = self.pack
        self.assertEqual(len(q.order), 1266)
        self.assertNotEqual(q.order, list(q.points))
        self.assertEqual([sum(e.kind == kind for e in q.weights) for kind in ("same", "cross")],
                         [696, 1883])
        self.assertEqual(sum(e.frames[1] - e.frames[0] == 2 for e in q.weights), 211)
        for o in b.ORBITS:
            for kind in ("same", "cross"):
                self.assertEqual(sum(v for e, v in q.weights.items() if e.kind == kind and e.orbit == o),
                                 F(1, 8))
        out = io.StringIO()
        b.write_csv(b.tabulate(q, None, "prediction_only", "coverage"), out)
        self.assertEqual(out.getvalue(), (b.HERE / "coverage.csv").read_text(encoding="utf-8"))
        text = json.dumps(b.audit(q), indent=2, sort_keys=True, allow_nan=False) + "\n"
        self.assertEqual(text, (b.HERE / "audit.json").read_text(encoding="utf-8"))

    def test_bad_sheet(self):
        sheet = self.sheet
        rows = sheet["records"]
        ok = next(i for i, r in enumerate(rows) if not r["flags"])
        bad = next(i for i, r in enumerate(rows) if r["flags"])
        for i, edits in [(ok, {"relative_mm": v}) for v in [None, True, .5, 1, 2**31]] + [
                (bad, {"flags": [], "relative_mm": 0}), (bad, {"relative_mm": 0}),
                (ok, {"flags": ["ignored"], "relative_mm": None}), (ok, {"spare": 0})]:
            copy = list(rows)
            copy[i] = dict(copy[i], **edits)
            with self.assertRaises(ValueError):
                b.parse_sheet(self.pack, dict(sheet, records=copy))
        for change in [dict(modification="metres"), dict(records=rows[:-1]),
                       dict(records=rows[::-1]), dict(records=rows[1:] + [rows[1]])]:
            with self.assertRaises(ValueError):
                b.parse_sheet(self.pack, dict(sheet, **change))

    def test_flat_absent(self):
        q = self.pack
        flat = b.parse_sheet(q, b.artificial(q, "flat"))
        absent = b.parse_sheet(q, b.artificial(q, "absent"))
        for k in ("same", "cross"):
            rows = list(b.lines(q, "common_disc", k, flat))
            keep = [r for r in rows if not r.drop]
            self.assertTrue(all(r.y == 0 for r in keep))
            self.assertEqual(b.mass(keep), F(1589, 2208) if k == "same" else F(655933, 919296))
            missed = list(b.lines(q, "common_disc", k, absent))
            self.assertTrue(all(r.drop for r in missed))
            self.assertEqual(b.coverage(missed, [])["reference_edges"], len(keep))
            score = b.metrics([], 4, True, False)
            self.assertEqual(score["mae_orig_m"], 0)
            self.assertIsNone(score["mae_cond_m"])
            self.assertIsNone(score["full_scope_mae_m"])
            for cap in b.CAPS:
                interval = b.bounds(missed, 4, cap)
                self.assertLessEqual(interval["service_hi_m"], cap * float(b.mass(keep)) + 1e-12)
                self.assertAlmostEqual(interval["latent_hi_m"] - interval["service_hi_m"],
                                       cap * float(1 - b.mass(keep)))

    def test_shifts_and_loss(self):
        q = self.pack
        mm, _ = self.pattern
        moved = dict(mm)
        shifts = {site: i * 10**17 for i, site in enumerate(q.status, 1)}
        for k, v in mm.items():
            if v is not None:
                moved[k] = v + shifts[q.points[k]["site"]]
        for e in q.weights:
            self.assertEqual(b.reference(e, mm), b.reference(e, moved))
        for k in ("same", "cross"):
            rows = [r for r in b.lines(q, "common_disc", k, self.pattern) if not r.drop]
            degree = Counter(a for r in rows for a in (r.e.a, r.e.b))
            key, count = degree.most_common(1)[0]
            self.assertGreater(count, 1)
            ref = b.parse_sheet(q, b.artificial(q, "pattern", [key]))
            remaining = [r for r in b.lines(q, "common_disc", k, ref) if not r.drop]
            self.assertEqual(len(remaining), len(rows) - count)
            y = {r.e: r.y for r in rows}
            self.assertTrue(all(key not in (r.e.a, r.e.b) and r.y == y[r.e] for r in remaining))
            self.assertEqual(b.mass(remaining), sum(r.w for r in rows if key not in (r.e.a, r.e.b)))


    def test_explicit_entry_and_controls(self):
        # Path.read_bytes is mocked. Only the constructed in-memory sheet is supplied.
        buf = io.StringIO()
        with patch.object(b, "bundle", return_value=self.pack), \
                patch.object(Path, "read_bytes", return_value=b.canonical(self.sheet)) as mock, \
                redirect_stdout(buf):
            b.main(["--relative", "VIRTUAL.json"])
            mock.assert_called_once()
        rows = list(csv.DictReader(io.StringIO(buf.getvalue())))
        self.assertEqual(len(rows), 4 * 2 * 17 * 6)
        self.assertTrue(all(not r["full_scope_mae_m"] for r in rows))
        for domain in b.DOMAINS:
            for kind in ("same", "cross"):
                subset = {(r["scope"], r["method"]): r for r in rows
                          if r["domain"] == domain and r["kind"] == kind}
                for m in b.METHODS:
                    row = subset["all", m]
                    value = float(row["mae_orig_m"])
                    self.assertAlmostEqual(value, sum(float(subset[str(o), m]["mae_orig_m"])
                                                      for o in b.ORBITS))
                    for o in b.ORBITS:
                        self.assertAlmostEqual(value, float(subset[str(o), m]["mae_orig_m"])
                                               + float(subset[f"omit_{o}", m]["mae_orig_m"]))
                    if m != "gs":
                        self.assertAlmostEqual(float(row["G_cond_m"]), float(row["mae_cond_m"])
                                               - float(subset["all", "gs"]["mae_cond_m"]))
        # Independent arithmetic from endpoint tuples and a flat list of weights.
        mm, _ = self.pattern
        pred = self.pack.values["common_disc"]
        terms = []
        for e, w in self.pack.weights.items():
            if e.kind != "same" or pred[e.a] is None or pred[e.b] is None:
                continue
            diff = mm[e.b] - mm[e.a]
            errs = [abs((pred[e.b][j] - pred[e.a][j]) * 1000 - diff) for j in (4, 3)]
            terms.append(float(w) * (errs[0] - errs[1]))
        primary = next(r for r in rows if r["domain"] == "common_disc" and r["kind"] == "same"
                       and r["scope"] == "all" and r["method"] == "inverse")
        self.assertAlmostEqual(sum(terms) / 1000, float(primary["G_orig_m"]), places=13)
        self.assertFalse(primary["full_scope_gain_m"])

    def test_direction_not_identified(self):
        # Two extreme artificial references, consistent at shared endpoints and rounded to mm.
        # Neither is an estimate of the withheld readings.
        q = self.pack
        vals = q.values["common_disc"]
        for j, sign in [(4, -1), (b.G, 1)]:
            sheet = b.artificial(q, "flat")
            anchors = {}
            for row in sheet["records"]:
                if row["flags"]:
                    continue
                key = row["key"]
                v = vals[key]
                site = q.points[key]["site"]
                z = 0 if v is None else round(1000 * v[j])
                row["relative_mm"] = z - anchors.setdefault(site, z)
            ref = b.parse_sheet(q, sheet)
            keep = [r for r in b.lines(q, "common_disc", "same", ref) if not r.drop]
            metrics = b.metrics(keep, 4, True, False)
            self.assertGreater(metrics["D_cond_m"], .002)
            self.assertGreaterEqual(sign * metrics["G_cond_m"], metrics["D_cond_m"] - .002 - 1e-10)
            for cap in b.CAPS:
                limit = b.bounds(list(b.lines(q, "common_disc", "same", ref)), 4, cap)
                self.assertEqual(limit["service_lo_m"], limit["service_hi_m"])
                self.assertTrue(limit["latent_lo_m"] <= limit["service_lo_m"] <= limit["latent_hi_m"])

    def test_prediction_only(self):
        rows = list(b.tabulate(self.pack, None, "prediction_only", "measures"))
        self.assertTrue(all("G_cond_m" not in r and "mae_orig_m" not in r for r in rows))
        self.assertEqual({r["method"] for r in rows}, set(b.METHODS))
        edges = list(b.tabulate(self.pack, None, "prediction_only", "edges"))
        self.assertEqual(len(edges), 4 * (696 + 1883))
        self.assertTrue(all("reference_m" not in r and "gs_error_m" not in r for r in edges))


if __name__ == "__main__":
    unittest.main()
