"""TR01 integration checks. Only deterministic, invented records and heights."""

import copy
import json
import math
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import track_sensitivity as tr


def synthetic():
    out = []
    for day, n, level in (("20080312", 53, 1), ("20080629", 53, 2), ("20080326", 48, 3)):
        for i in range(n):
            lat = 45 + math.degrees((i - n // 2) * 1.5 / 1737.4) * (1 if level == 3 else -1)
            out.append(
                dict(
                    day=day,
                    row=300 + i,
                    lat=lat,
                    lon=130.0,
                    edge_ok=i + 1 < n,
                    reference=0.0,
                    gs=0.0,
                    inverse=float(i * i),
                    stereo=float(level),
                    prior=0.0,
                    joint=-1.0,
                )
            )
    return out


def run(rows):
    out = tr.sensitivity(rows)
    txt = json.dumps(out, allow_nan=False)
    assert json.loads(txt) == out and '"reference"' not in txt
    return out["comparisons"]


class TestScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = synthetic()
        orig = copy.deepcopy(cls.full)
        conflicts = {k: ModuleType(k) for k in ("geometry", "score", "shift", "paired")}
        before = list(sys.path)
        tr._modules.cache_clear()
        with patch.dict(sys.modules, conflicts):
            cls.base = run(cls.full)
            assert all(sys.modules[k] is v for k, v in conflicts.items())
            assert sys.path == before
        assert cls.full == orig

    def test_mean_and_sign(self):
        base = self.base
        self.assertEqual(list(base), ["inverse", "stereo", "prior", "joint"])
        z = base["stereo"]["point"]["equal_pass"]
        self.assertEqual((z["n"], z["gap_m"]), (154, 2))
        self.assertEqual(z["quantization_m"]["0.5"], [1.0, 2.0])
        self.assertNotIn("affine_m", z)
        self.assertNotIn("chord_6km", base["stereo"])
        self.assertEqual(base["prior"]["edge"]["equal_pass"]["quantization_m"]["1"], [0.0, 0.0])
        self.assertEqual(base["joint"]["point"]["equal_pass"]["gap_m"], 1.0)
        for kind in ("edge", "point"):
            for method in base.values():
                for z in [method[kind]["equal_pass"], *method[kind]["by_day"].values()]:
                    for family in ("quantization_m", "affine_m"):
                        for lo, hi in z.get(family, {}).values():
                            self.assertTrue(lo <= z["gap_m"] <= hi)
        e = base["inverse"]["edge"]["equal_pass"]
        self.assertEqual((e["n"], e["eligible"], e["total"]), (151, 151, 151))
        self.assertEqual(e["affine_m"]["5,1"], e["affine_m"]["20,1"])
        self.assertEqual(e["affine_m"]["5,5"], e["affine_m"]["20,5"])

    def test_chords(self):
        z = self.base["inverse"]["chord_6km"]["equal_pass"]
        # Equally spaced 1.5 km samples, 4 steps each side. The chord of i^2 is 16.
        self.assertEqual(z["n"], 130)
        self.assertAlmostEqual(z["gap_m2"], 256.0, places=8)
        self.assertAlmostEqual(z["control_rmse_m"], 16.0, places=9)

    def test_no_edges_no_effect_on_point_or_chord(self):
        out = run([dict(p, edge_ok=False) for p in self.full])
        for name, pair in out.items():
            self.assertEqual(pair["point"], self.base[name]["point"])
            self.assertEqual(pair["edge"]["equal_pass"]["status"], "missing")
            self.assertEqual(pair["edge"]["equal_pass"]["eligible"], 0)
        self.assertEqual(out["inverse"]["chord_6km"], self.base["inverse"]["chord_6km"])

    def test_qp_shared_vertices_and_no_reconnection(self):
        rows = synthetic()
        for r in rows:
            i = r["row"] - 300
            r["inverse"] = 1.5 * i if i < 3 else None
            if i == 1:
                r["prior"] = None
            if i == 7:
                r["edge_ok"] = False
            if i == 13:
                r["reference"] = None
        results = run(rows)
        a = results["inverse"]["edge"]["equal_pass"]
        self.assertEqual((a["n"], a["gap_m"]), (6, 1.5))
        self.assertEqual(a["quantization_m"]["0.5"], [0.5, 1.5])
        self.assertEqual(a["quantization_m"]["1"], [-0.5, 1.5])
        self.assertEqual(results["inverse"]["chord_6km"]["equal_pass"]["status"], "missing")
        # Each pass loses one flagged edge, two for reference, two more for prior.
        self.assertEqual(results["stereo"]["edge"]["equal_pass"]["n"], 142)
        self.assertEqual(results["prior"]["edge"]["equal_pass"]["n"], 136)
        self.assertEqual(results["inverse"]["point"]["equal_pass"]["n"], 9)
        self.assertEqual(results["stereo"]["point"]["equal_pass"]["n"], 151)
        # Mask second active edge. Both QP and SN must operate on exactly one edge.
        for p in rows:
            if p["row"] == 301:
                p["edge_ok"] = False
        b = run(rows)["inverse"]["edge"]["equal_pass"]
        self.assertEqual(b["n"], 3)
        self.assertEqual(b["quantization_m"]["1"], [-1.5, 1.5])
        # The geodesic computation is binary64. Verify both masks against
        # the analytic step for a regular orbit, without assuming bitwise ties.
        for result in (a, b):
            for key, half in (("5,1", 1), ("5,5", 5)):
                expected = 1.5 - 2 * half * (2 / 52 + 2 / 52 + 2 / 47) / 3
                self.assertAlmostEqual(result["affine_m"][key][0], expected, places=11)
        for p in rows:
            if p["row"] == 302:
                p["inverse"] = -70.0
        self.assertEqual(run(rows)["inverse"]["edge"]["equal_pass"], b)

    def test_shape_support_and_missing_day(self):
        rows = synthetic()
        for p in rows:
            i = p["row"] - 300
            p["inverse"] = 2 * i + 7.0
            if p["day"] == "20080312" and i == 25:
                p["gs"] = None
            if p["day"] == "20080629" and i % 2:
                p["inverse"] = None
            if p["day"] == "20080326":
                p["inverse"] = None
        data = run(rows)
        z = data["inverse"]
        ch = z["chord_6km"]["by_day"]["20080312"]
        self.assertEqual((ch["n"], ch["total"]), (42, 45))
        self.assertAlmostEqual(ch["gap_m2"], 0, places=14)
        self.assertEqual(z["chord_6km"]["equal_pass"]["missing_days"], ["20080629", "20080326"])
        self.assertEqual(z["point"]["equal_pass"]["missing_days"], ["20080326"])
        self.assertEqual(z["edge"]["equal_pass"]["missing_days"], ["20080629", "20080326"])
        self.assertEqual(data["prior"]["point"]["equal_pass"]["status"], "ok")
        no_day = run(rows[:53])
        self.assertEqual(no_day["joint"]["edge"]["by_day"]["20080326"]["reason"], "absent_pass")

    def test_bad_records(self):
        for key, value, index in (
            ("gs", math.inf, 0),
            ("reference", math.nan, 2),
            ("edge_ok", 1, 1),
            ("edge_ok", True, 52),
            ("row", 300, 1),
            ("day", "unknown", 0),
        ):
            rows = synthetic()
            rows[index][key] = value
            with self.assertRaises(ValueError):
                tr.sensitivity(rows)
        with self.assertRaises(ValueError):
            tr.sensitivity(self.full[1:])
        rows = synthetic()
        del rows[7]["edge_ok"]
        with self.assertRaises(ValueError):
            tr.sensitivity(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
