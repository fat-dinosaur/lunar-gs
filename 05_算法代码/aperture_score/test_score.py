"""Whole-design artificial acceptance and adversarial tests. No real job is opened."""
from copy import deepcopy
from fractions import Fraction as F
import json
from time import perf_counter
import unittest

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from eimmart_score import decide
from jackson_shift import bounds as original

from . import audit, eligibility, evaluate, rehearse, validate_protocol
from .horizontal import FIELDS, PAIRS, _aggregate, _arrays, _one, _track, array_hash, envelope
from .inputs import digest, encode, normalize
from .synthetic import made, Tables


def tamper(files, name, payload):
    """Even a recomputed file digest does not fix inconsistent reports."""
    out = dict(files)
    out[name] = payload
    m = json.loads(files["audit.json"])
    m["files"][name] = dict(bytes=len(payload), sha256=digest(payload))
    out["audit.json"] = encode(m)+b"\n"
    return out


class Checks(unittest.TestCase):
    def test_thresholds(self):
        mass = [F(1, 26)]*13
        values = [F(1, 1300)]*13
        self.assertFalse(decide(values, mass)["passes"])
        values[0] += F(1, 2**88)
        self.assertTrue(decide(values, mass)["passes"])
        self.assertTrue(decide([-x for x in values], mass)["reverse_passes"])
        self.assertFalse(decide([F(1, 8)]+[0]*12, mass)["passes"])
        self.assertFalse(decide([F(1, 100)]*12+[0], [F(1, 13)]*12+[0])["passes"])

    def test_contract(self):
        self.assertTrue(validate_protocol())
        with self.assertRaises(ValueError):
            validate_protocol({"id": "E020"})
        rows, records, tables = made()
        eligible = eligibility(rows)
        self.assertEqual(len(eligible), 3374)
        self.assertTrue(all(eligible.values()))
        for wrong in (False, 1, None):
            with self.assertRaises(ValueError):
                evaluate(rows, records, tables, primary_pass=wrong, extension=True)
        with self.assertRaises(ValueError):
            evaluate(rows, records, tables, primary_pass=True, extension=1)
        for bad in ("order", "job", "schema", "domain", "edge"):
            r = deepcopy(rows[0])
            if bad == "order":
                r["spots"].reverse()
            elif bad == "job":
                r["binding"]["job_sha256"] = "0"*64
            elif bad == "schema":
                r["binding"]["schema"] = "E020.image-only.1"
            elif bad == "domain":
                r["spots"][0]["fixed"]["point_full"] = False
            else:
                r["same_edges"][0]["inv_weight"] += 1
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                eligibility([r, *rows[1:]])
        for attack in ({"relative_mm": True}, {"relative_mm": 1}, {"radius_mm": 0},
                       {"relative_mm": 0.0}, {"local_id": "other"}, {"reason": "fake"}):
            with self.subTest(attack=attack), self.assertRaises(ValueError):
                normalize(rows, [dict(records[0], **attack), *records[1:]])
        with self.assertRaises(ValueError):
            normalize(rows, {})
        with self.assertRaises(ValueError):
            normalize(rows, [records[0], dict(records[1], relative_mm=2**31-1), *records[2:]])
        refs = {r["local_id"]: r["relative_mm"] for r in reversed(records)}
        self.assertEqual(normalize(rows, refs)[0], records)
        refs[records[1]["local_id"]] = None
        self.assertEqual(normalize(rows, refs)[2]["unspecified_missing"], 1)
        refs[records[1]["local_id"]] = dict(relative_mm=None, reason="radius_nonpositive")
        self.assertEqual(normalize(rows, refs)[2]["radius_nonpositive"], 1)

    def test_table_binding(self):
        rows, records, tables = made()
        key = "001"
        row = rows[0]
        pin = row["files"]["pressure.npz"]
        keys = row["binding"]["position"]["point_keys"]
        refs = {r["local_id"]: r["relative_mm"] for r in records}
        for bad in ("key", "axis", "support", "hash", "dtype", "nan"):
            data = tables[key]
            if bad == "key":
                data["key"] = data["key"][::-1]
            elif bad == "axis":
                data["axis_m"][1] += .001
            elif bad == "support":
                data["full"][0, 0, 0] = False
            elif bad == "hash":
                data["disc_m"][0, 0, 0, 0] += .001
            elif bad == "dtype":
                data["disc_m"] = data["disc_m"].astype("f4")
            else:
                data["disc_m"][0, 0, 0, 0] = np.nan
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _arrays({key: data}, key, pin, keys)
        row["spots"][0]["common"]["disc_m"][0] += .001
        with self.assertRaisesRegex(ValueError, "zero node"):
            # Keep the registered table unchanged while changing the claimed zero.
            array = tables[key]
            array["disc_m"][0, 0] = 0.5
            _track({key: array}, [row], refs)

    def test_envelope(self):
        # All seven inherited components agree, plus a check of the last three
        # against actual interior gains, using an arbitrary signed P1 field.
        rng = np.random.default_rng(220503)
        w = np.array([.03, .02, .04])
        raw = rng.normal(0., 5., (3, 10, 289))
        eta = rng.uniform(0, .02, (3, 10))
        for radius in (3, 6):
            g = original.geometry(radius)
            pieces = envelope(g, raw, w, eta)
            old = original.envelope(g, raw, w, eta)
            for a, b in zip(pieces, old, strict=True):
                np.testing.assert_allclose(a[..., :7], b, atol=1.e-14, rtol=0)
            low, high = original.extrema(g, pieces)
            tested = 0
            for tri in g.tri:
                q = rng.dirichlet(np.ones(3))
                point = (np.stack((tri % 17, tri//17), axis=1)-8)*.75
                if np.linalg.norm(q@point) > radius:
                    continue
                err = rng.uniform(-eta, eta)
                risk = w @ np.minimum(abs(raw[:, :, tri]@q+err), 5.)
                gain = np.array([risk[a]-risk[b] for a, b in PAIRS])
                self.assertTrue(np.all(low <= gain+1.e-12) and np.all(gain <= high+1.e-12))
                tested += 1
            self.assertGreater(tested, 40)

    def test_partial_box(self):
        rows, records, tables = made()
        r = rows[0]
        table = tables["001"]
        table["full"][:, :4, :] = False
        table["disc_m"][:, :, :4, :] = np.nan
        r["files"]["pressure.npz"]["arrays"] = {k: array_hash(v) for k, v in table.items()}
        for s in r["spots"]:
            s["pressure"]["6"].update(nodes_full=13*17, circle_full=False, box_full=False,
                                       numerical_m=None, interpolation_m=None)
        refs = {x["local_id"]: x["relative_mm"] for x in records}
        t = _track({"001": table}, [r], refs)
        small = _one(t, 3)
        wide = _one(t, 6)
        i, j = FIELDS.index("core"), FIELDS.index("nominal")
        self.assertGreater(small.mass[i], 0)
        self.assertEqual(small.mass[i], wide.mass[j])
        self.assertEqual(wide.mass[i], 0)
        self.assertEqual(wide.mass[FIELDS.index("uncertified_service")], wide.mass[j])
        _, result = _aggregate([wide], 6)
        a, b = result["single_disk"]["service_weight_range_nodes"]
        self.assertEqual(a, 0.)
        self.assertAlmostEqual(b, float(wide.mass[j]))
        self.assertAlmostEqual(result["single_disk"]["max_lost_weight_nodes"], b)
        self.assertEqual(result["single_disk"]["core_outer_m"], [[0.]*10]*2)

    def test_boundary_recount(self):
        from eimmart_score.synthetic import boundary_fixture
        from . import score
        r, records = boundary_fixture()
        rows, _, _ = made()
        for new, other in zip(rows, r, strict=True):
            for s, x in zip(new["spots"], other["spots"], strict=True):
                for d in ("common6", "common", "fixed"):
                    s[d]["disc_m"][2:4] = x["common6"]["disc_m"][2:4]
        summary, _ = score(rows, records, False)
        q = summary["primary"]
        self.assertEqual(q["net_m"], .01)
        self.assertTrue(F(q["exact"]["net_m"]) > F(1, 100))
        self.assertTrue(q["passes"])
        self.assertFalse(q["binary64"]["passes"])
        self.assertIn("passes", summary["fp_comparison"]["prior_vs_gs"]["changed"])

    def test_full_and_report(self):
        rows, records, tables = made()
        start = perf_counter()
        files = evaluate(rows, records, tables, primary_pass=True, extension=True)
        manifest = audit(files, expected_sha256=digest(files["audit.json"]))
        self.assertEqual(manifest["conclusions"], dict(primary=True, primary_reverse=False,
                                                        secondary=True, traditional=False))
        summary = json.loads(files["summary.json"])
        self.assertEqual(summary["primary"]["exact"]["net_m"], "1789/5824")
        self.assertEqual(summary["crosscheck"]["decision_differences"], 0)
        self.assertEqual(len(summary["fp_comparison"]), 10)
        self.assertFalse(any(b"relative_mm" in v or b"reference_mm" in v for v in files.values()))
        h = json.loads(files["horizontal.json"])
        self.assertTrue(h["radii"]["3"]["single_disk"]["service_node_reversal"][0])
        for r in ("3", "6"):
            # At an eastward shift +r the candidate maximizes its absolute slot slope.
            low = h["radii"][r]["orbit_disk"]["service_nodes"]["min"]["gain_m"][0]
            self.assertAlmostEqual(low, (0.25-(.0625+.125*int(r)))*1789/1092, places=12)
        for name in files:
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit(dict(files, **{name: files[name]+b" "}))
        with self.assertRaises(ValueError):
            audit(files, expected_sha256="0"*64)
        for k in ("primary", "expose"):
            altered = deepcopy(summary)
            if k == "primary":
                altered["primary"]["passes"] = False
            else:
                altered["relative_mm"] = [0]
            with self.assertRaises(ValueError):
                audit(tamper(files, "summary.json", encode(altered)+b"\n"))
        h["radii"]["3"]["orbit_disk"]["service_nodes"]["max"]["index"][0][0] = 0
        with self.assertRaises(ValueError):
            audit(tamper(files, "horizontal.json", encode(h)+b"\n"))
        print("full", round(perf_counter()-start, 3), "seconds with adversarial checks",
              sum(len(v) for v in files.values()), "bytes", flush=True)

    def test_refusal(self):
        rows, rec, tables = made(False)
        files = evaluate(rows, rec, tables, primary_pass=True, extension=False)
        s = json.loads(files["summary.json"])
        self.assertEqual(s["reference_reasons"], {"prediction_missing": 3374})
        self.assertEqual(s["conclusions"], dict(primary=False, primary_reverse=False,
                                                secondary=None, traditional=None))
        for group in s["groups"].values():
            for d in ("common6", "common", "fixed"):
                for m in group[d]["methods"].values():
                    self.assertEqual([m["service"+str(c)] for c in (1, 5, 20)], [1., 5., 20.])
                    self.assertIsNone(m["mae_m"])
        with self.assertRaises(ValueError):
            normalize(rows, [dict(rec[0], relative_mm=0, reason=""), *rec[1:]])

    def test_mixed(self):
        rows, records, _ = made()
        empty, _, _ = made(False)
        # One full refusal and a different removal from common only.
        rows[0] = empty[0]
        for row in rows[1:4]:
            i = int(row["binding"]["position"]["key"])-1
            row["center"]["common"] = empty[i]["center"]["common"]
            row["files"] = empty[i]["files"]
            for s, t in zip(row["spots"], empty[i]["spots"], strict=True):
                s["common"] = t["common"]
                s["pressure"] = t["pressure"]
        for r in records:
            if r["window"] == rows[0]["binding"]["position"]["site"]:
                r.update(relative_mm=None, reason="prediction_missing")
        records[-1].update(relative_mm=None, reason="radius_missing")
        files = evaluate(rows, records, Tables(rows), primary_pass=True, extension=False)
        s, h = (json.loads(files[k+".json"]) for k in ("summary", "horizontal"))
        six = s["primary"]
        self.assertTrue(six["passes"])
        self.assertIsNone(s["conclusions"]["secondary"])
        self.assertGreater(six["coverage"], h["nominal"]["coverage"])
        self.assertNotEqual(six["exact"]["net_m"], h["anchors"][0]["exact_gain_m"])
        self.assertEqual(s["reference_reasons"]["radius_missing"], 1)
        self.assertAlmostEqual(s["groups"]["same_disc"]["common"]["coverage"], h["nominal"]["coverage"])

    def test_rehearsals(self):
        rows, _, tables = made()
        check = rehearse(rows, tables, extension=True)
        self.assertEqual(check["empty"]["same_disc"]["common6"]["n"], 0)
        self.assertEqual(check["all"]["same_disc"]["common6"]["n"], 5648)
        self.assertEqual(check["all"]["cross_disc"]["common"]["n"], 8179)
        self.assertEqual(check["eligible_count"], 3374)
        self.assertEqual(check["eligible_sha256"],
                         "a01eda15919707c097d53d95d9ec24a6f98f734b29cbf818a16fb6b148ec2b55")


if __name__ == "__main__":
    with threadpool_limits(1):
        suite = unittest.main(verbosity=2, exit=False)
    print("peak_working_set_bytes", psutil.Process().memory_info().peak_wset)
    raise SystemExit(not suite.result.wasSuccessful())
