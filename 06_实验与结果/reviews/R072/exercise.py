"""Synthetic producer for integration tests only. Never imported by the reviewer."""
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
from time import perf_counter
import unittest

from . import recount
from .public import EDGES, sha

# Consumer ('recount') is already imported with only the standard library.
# Only this artificial producer calls the system under review to obtain 'files'.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "05_算法代码"))
from aperture_score import evaluate
from aperture_score.synthetic import made, Tables


def prepare(case):
    rows, records, tables = made(case != "refusal")
    if case == "mixed":
        missing = made(False)[0]
        rows[0] = missing[0]
        for i in range(1, 364, 53):
            row = rows[i]
            row["center"]["common"] = missing[i]["center"]["common"]
            row["files"] = missing[i]["files"]
            for s, t in zip(row["spots"], missing[i]["spots"], strict=True):
                s.update(common=t["common"], pressure=t["pressure"])
        origins = {}
        for i, r in enumerate(records):
            w = r["window"]
            if w == rows[0]["binding"]["position"]["site"]:
                r.update(relative_mm=None, reason="prediction_missing")
            elif i % 19 == 0 or i % 43 == 0:
                r.update(relative_mm=None, reason="radius_missing" if i % 19 else "radius_nonpositive")
            else:
                value = r["relative_mm"] + int(r["local_id"][-1])*125 + i % 7
                if i % 109 == 0:
                    value -= 31003
                r["relative_mm"] = value - origins.setdefault(w, value)
        for row in rows[1:]:
            for s in row["spots"]:
                s["fixed"]["point_m"][0] += .001*s["spot"]
        tables = Tables(rows)
    if case == "boundary":
        size = sum(Q(int(b[-1]) - int(a[-1]), den) for (kind, _), edges in EDGES.items()
                   if kind == "same" for a, b, den in edges)
        slope = float(Q(1, 100)/size)
        for r in records:
            r["relative_mm"] = 0
        for row in rows:
            for s in row["spots"]:
                s["common6"]["disc_m"][2:4] = [s["spot"]*slope, 0.]
    files = evaluate(rows, records, tables, primary_pass=True, extension=case != "refusal")
    return rows, records, files


def run(case):
    rows, records, files = prepare(case)
    start = perf_counter()
    result = recount(rows, records, files)
    elapsed = perf_counter() - start
    assert result["verified"] is True and result["audit_sha256"] == sha(files["audit.json"])
    assert len(result["contrasts"]) == 10 and result["checks"]["strata"] == 1352
    assert len(json.dumps(result, allow_nan=False)) < 32000
    print(case, round(elapsed, 3), result["conclusions"], result["contrasts"][0]["net_m"],
          [p["available"] for p in result["contrasts"][:2]], flush=True)
    return result


class Integration(unittest.TestCase):
    def test_full(self):
        r = run("full")
        self.assertEqual(r["contrasts"][0]["net_m"], "1789/5824")
        self.assertTrue(r["conclusions"]["primary"] and r["conclusions"]["secondary"])
        self.assertFalse(r["conclusions"]["traditional"])

    def test_mixed(self):
        r = run("mixed")
        self.assertTrue(r["conclusions"]["traditional"] and all(r["traditional_flags"].values()))
        self.assertFalse(r["conclusions"]["secondary"])
        a, b = r["contrasts"][:2]
        self.assertTrue(0 < b["available"] < a["available"] < a["predicted"] < 5648)

    def test_refusal(self):
        r = run("refusal")
        self.assertEqual(r["conclusions"], dict(primary=False, primary_reverse=False,
                                                secondary=None, traditional=None))
        for p in r["contrasts"]:
            self.assertEqual((p["before_m"], p["after_m"], p["net_m"], p["coverage"]),
                             ("5", "5", "0", "0"))

    def test_boundary(self):
        r = run("boundary")
        p = r["contrasts"][0]
        self.assertTrue(p["fp_differs"] and p["passes"])
        self.assertGreater(Q(p["net_m"]), Q(1, 100))


if __name__ == "__main__":
    unittest.main(verbosity=2)
