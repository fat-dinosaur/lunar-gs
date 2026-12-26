"""CPU-only verification. Builds artificial objects in memory, never calls the real CLI."""
from copy import deepcopy
import math
import unittest

from identity import (HERE, IDS, MID, N, PINS, decode, encode, manifest, np, run_git,
                      sensor, sha, specification, unpack)
from discs import Domain, RADIUS, bounds, disk, endpoint, observable, point, pressure_meta, sampled
from logic import E, S, audit_maps, decide, directed, mode
from synthetic import Fixture, charts, decisions, pack, peak, station_data
from witness import examine, reviewed, station_check


def mean_abs(x):
    """Uniform circular mean of |x+u| for radius R, from the semicircular marginal."""
    a = np.abs(x)
    q = np.minimum(a/RADIUS, 1.)
    v = np.sqrt(1-q*q)
    return (2*a*(np.arcsin(q)+q*v)+4*RADIUS*v**3/3)/np.pi


class Integration(unittest.TestCase):
    def test_crease_oracle(self):
        # Six different continuous P1 graphs, several diagonal and off-axis creases.
        z = np.stack([np.ones_like(E), E, S, abs(E-1.5), abs(S+3.), abs(E-S-1.5)])
        p = np.array([.913, -1.175])
        vals = sampled(z, p, np.ones((17, 17), bool))
        x, y = np.meshgrid(np.arange(-6., 6.01, .75)+p[0], np.arange(-6., 6.01, .75)+p[1])
        oracle = np.stack([np.ones_like(x), x, y, mean_abs(x-1.5), mean_abs(y+3.),
                           math.sqrt(2)*mean_abs((x-y-1.5)/math.sqrt(2))])
        np.testing.assert_allclose(vals, oracle, rtol=0, atol=1e-11)
        np.testing.assert_allclose(disk(z, p), oracle[:, 8, 8], atol=1e-11, rtol=0)
        x, y = p
        np.testing.assert_allclose(point(z, p), [1., x, y, abs(x-1.5), abs(y+3), abs(x-y-1.5)],
                                   rtol=0, atol=1e-12)
        interp, numeric = bounds(z[:, 55:72, 55:72])
        self.assertTrue((numeric > 0).all())
        np.testing.assert_allclose(interp, np.array([0, 0, 0, 1, 1, np.sqrt(2)])*.75**2/(np.pi*2.5))

    def test_tangent_and_hole(self):
        mask = np.ones((N, N), bool)
        mask[MID, MID+3] = False
        p = np.array([.5, 0.])
        region = Domain(mask)
        z = np.ones((6, N, N))
        q = endpoint(z, region, p)
        self.assertEqual(q["clearance_m"], 2.5)
        self.assertTrue(q["point_full"])
        self.assertFalse(q["disc_full"] or region.nodes(p)[8, 8])
        self.assertTrue(region.nodes(p-[1e-6, 0])[8, 8])
        mask[:] = True
        mask[MID+6, MID+6] = False
        region = Domain(mask)
        p = np.zeros(2)
        ok = region.nodes(p)
        info = pressure_meta(z, region, p, region.distance(p), ok)
        self.assertTrue(info["3"]["box_full"] and info["6"]["circle_full"])
        self.assertFalse(info["6"]["box_full"] or ok[-1, -1])
        self.assertIsNone(info["6"]["interpolation_m"])
        self.assertEqual(info["3"]["nodes_full"], 81)
        self.assertEqual(info["6"]["nodes_full"], 288)

    def test_incomplete_fold_and_exit(self):
        h = np.zeros((N, N))
        motion = np.zeros((2, N, N, 2))
        motion[0, 40, 40, 0] = 2
        motion[1, 0, 0, 1] = -1
        h[40, 40] = h[0, 0] = 1.5
        h[41, 41] = np.nan
        valid, count = directed(h, np.zeros_like(h), motion)
        self.assertGreaterEqual(count, 1)
        self.assertFalse(valid[40:42, 40:42].any() or valid[0, 0])
        self.assertTrue(valid[MID, MID])

    def test_plane_filter_and_domain(self):
        a, counts = charts()
        result = dict(chosen=peak(0, .88), counts=counts)
        audit_maps(a, result)
        for label, val in [("stereo_inside", False), ("common", False), ("fixed", False),
                           ("gs_valid", False), ("inverse_usable", False), ("joint_coverage", .86),
                           ("stereo", 1.), ("raw", 6.), ("prior", 4.)]:
            wrong = deepcopy(a)
            wrong[label][MID, MID] = val
            with self.subTest(label=label), self.assertRaises(ValueError):
                audit_maps(wrong, result)
        a["gs"][2, 2] = .1
        with self.assertRaises(ValueError):
            audit_maps(a, result)

    def test_archive(self):
        a = {"x": np.arange(4, dtype="<f8")}
        raw, ledger = pack(a)
        spec = {"x": ((4,), "<f8")}
        np.testing.assert_array_equal(unpack(raw, ledger, spec)["x"], a["x"])
        for wrong in ({"x": ((2, 2), "<f8")}, {"y": ((4,), "<f8")}, {"x": ((4,), "<i8")}):
            with self.assertRaises(ValueError):
                unpack(raw, ledger, wrong)
        with self.assertRaises(ValueError):
            unpack(raw+b"!", ledger, spec)
        ledger["arrays"]["x"] = sha(b"wrong")
        with self.assertRaises(ValueError):
            unpack(raw, ledger, spec)


class Sequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = Fixture(["ok", "no_overlap", "plane_support"]*73)

    def test_entire_ledger(self):
        src = self.src
        report = examine(src, src.expected, src.revision)
        self.assertNotIn("approved", report)
        self.assertEqual(report["n"], 219)
        self.assertEqual(report["phase_counts"], dict(mapped=73, initial=73, search=73))
        self.assertEqual(report["totals"], dict(frames=612, spots=1266, edges=696, array_count=3139,
                                                 valid_nodes=122536, total_nodes=365874))
        self.assertLess(report["max_pressure_error_m"], 1e-11)
        self.assertEqual(report["support"]["box6"], report["support"]["common"])
        print("SYNTHETIC", report["totals"], "pressure max m", report["max_pressure_error_m"])
        data = encode(report)
        reviewed(data, data, sha(data))
        with self.assertRaises(ValueError):
            reviewed(data, data+b" ", sha(data))
        with self.assertRaises(ValueError):
            reviewed(data, data, sha(b"other"))

    def test_open_development_metadata_only(self):
        # Only the explicitly open development receipt. No author functions, NPZ, images or labels.
        blob = run_git(HERE, "cat-file", "blob", PINS["revision"]+
                       ":05_算法代码/double_right_image/development_receipt.json")
        d = decode(blob)
        self.assertEqual(d["binding"]["role"], "development")
        p = d["binding"]["position"]
        st = self.src.stations[int(p["key"])-1]
        self.assertEqual(p, st["position"])
        sensor(d["sensor"], st, {})
        self.assertEqual(decide(d["result"], st), "mapped")
        self.assertEqual(d["same_edges"], st["edges"])
        for v in d["spots"]:
            np.testing.assert_allclose(v["es_m"], st["beams"][v["key"]]["es_m"], atol=1e-9, rtol=0.)
        d["result"]["sparse"]["comparison"] = "conflict"
        with self.assertRaises(ValueError):
            decide(d["result"], st)

    def test_thresholds_and_veto(self):
        st = self.src.stations[0]
        for why, h, b, score, runner in [("weak", 0, 0, .37, .1), ("line_limit", 0, 35, .9, .2),
                                          ("height_limit", 300, 0, .9, .2), ("ambiguous", 0, 0, .9, .86)]:
            m = decisions("ok")["modes"]["balanced"]
            m.update(status=why, gap=score-runner, edge_m=320.-abs(h),
                     refined=[peak(h, score, b), peak(-160., runner)],
                     coarse=[peak(16*round(h/16), score, 3*round(b/3)), peak(-160., runner)])
            self.assertIsNone(mode(m))
            m["status"] = "ok"
            with self.assertRaises(ValueError):
                mode(m)
        r = decisions("no_competitor")
        for name in ("raw_challengers", "refined_challengers", "distinct_challengers", "competitor_gap"):
            del r[name]
        r["chosen"] = None
        r["modes"]["balanced"] = deepcopy(r["modes"]["balanced"])
        m = r["modes"]["balanced"]
        m["refined"] = m["refined"][:1]
        m["gap"] = .88+1.
        self.assertEqual(decide(r, st), "search")
        r["status"] = "ok"
        with self.assertRaises(ValueError):
            decide(r, st)
        r = decisions("local_competitor")
        rival = peak(320, .85)
        r.update(chosen=None, competitor_gap=.88-.85, refined_challengers=[rival], distinct_challengers=[rival])
        self.assertEqual(decide(r, st), "search")
        r["chosen"] = rival
        with self.assertRaises(ValueError):
            decide(r, st)
        r.update(status="unresolved_competition", chosen=None, refined_challengers=[None],
                 distinct_challengers=[], competitor_gap=None)
        self.assertEqual(decide(r, st), "search")

    def test_ledger_reordering_and_job(self):
        src = self.src
        raw = src.public("prediction.json")
        with self.assertRaises(ValueError):
            manifest(raw, "0"*64, src.stations)
        for change in ("duplicate", "swap", "source", "missing"):
            m = decode(raw)
            if change == "duplicate":
                m["records"][0] = m["records"][1]
            elif change == "swap":
                m["records"].reverse()
            elif change == "missing":
                m["records"].pop()
            else:
                m["job"]["prediction"]["05_算法代码/double_right/solver.py"] = "a"*64
                m["job_sha256"] = sha(encode(m["job"]))
            b = encode(m)
            with self.subTest(change=change), self.assertRaises(ValueError):
                manifest(b, sha(b), src.stations)

    def test_rehashed_corruptions(self):
        src = self.src
        rec = decode(src.public("prediction.json"))["records"][0]
        s = src.stations[0]
        raw = src.public("001.json")
        original = src.local("001", "pressure.npz")
        for change in ("dev", "spot_identity", "edge", "axis", "transpose", "node", "omission",
                       "crop", "wrong_disc", "direction", "margin", "gap", "bounds", "missing_box", "channels"):
            r = decode(raw)
            w = r["spots"][0]
            _, tab = station_data(s, True)
            if change == "dev":
                r["binding"]["role"] = "development"
                r["signature"] = sha(encode(r["binding"]))
            elif change == "spot_identity":
                w["key"] = r["spots"][1]["key"]
            elif change == "edge":
                edge = r["same_edges"][0]
                edge["key_a"], edge["key_b"] = edge["key_b"], edge["key_a"]
            elif change == "axis":
                tab["axis_m"] *= -1
            elif change == "transpose":
                tab["disc_m"] = tab["disc_m"].swapaxes(-2, -1).copy()
            elif change == "channels":
                tab["disc_m"][:, [3, 4]] = tab["disc_m"][:, [4, 3]]
            elif change == "node":
                tab["disc_m"][0, 5, 0, -1] += .003
            elif change == "omission":
                tab["full"][0, 1, 14] = False
                tab["disc_m"][0, :, 1, 14] = np.nan
            elif change == "crop":
                r["sensor"]["actual_line0"][0] += 1
            elif change == "wrong_disc":
                w["fixed"]["disc_m"][4] += 1e-4
            elif change == "direction":
                w["es_m"][1] *= -1
            elif change == "margin":
                w["pressure"]["6"]["circle_margin_m"] += .1
            elif change == "gap":
                r["result"]["competitor_gap"] += .25
            elif change == "bounds":
                w["pressure"]["6"]["interpolation_m"][3] += .001
            else:
                w["pressure"]["3"]["box_full"] = False
            payload, r["files"]["pressure.npz"] = pack(tab)
            altered = encode(r)
            try:
                src.public_data["001.json"] = src.local_data["001"]["receipt.json"] = altered
                src.local_data["001"]["pressure.npz"] = payload
                with self.subTest(change=change), self.assertRaises(ValueError):
                    station_check(src, s, dict(rec, receipt_sha256=sha(altered)), src.job, {})
            finally:
                src.public_data["001.json"] = src.local_data["001"]["receipt.json"] = raw
                src.local_data["001"]["pressure.npz"] = original

    def test_refusal_and_nulls(self):
        s = self.src.stations[1]
        summary, table = station_data(s, False)
        observable(s, {}, summary, table)
        summary["spots"][0]["common"]["point_m"][0] = 0.
        with self.assertRaises(ValueError):
            observable(s, {}, summary, table)
        out = decisions("plane_support")
        out["sparse"]["comparison"] = "consistent"
        with self.assertRaises(ValueError):
            decide(out, s)
        with self.assertRaises(ValueError):
            unpack(*pack(charts()[0]), specification(False, s["position"]["point_keys"])["maps.npz"])

    def test_full_valid_simulation(self):
        src = Fixture(["ok"]*219)
        report = examine(src, src.expected, src.revision)
        self.assertEqual(report["phase_counts"], {"mapped": 219})
        self.assertEqual(report["totals"]["valid_nodes"], 365874)
        self.assertEqual(report["totals"]["array_count"], 7665)
        self.assertLess(report["max_pressure_error_m"], 1e-11)
        for group in report["support"].values():
            self.assertEqual(group["beams"], 1266)
            self.assertEqual(group["edges"], 696)
            self.assertAlmostEqual(group["weight"], 1.)
        print("SYNTHETIC ALL", report["totals"], "pressure max m", report["max_pressure_error_m"])

    def test_virtual_publication(self):
        # An in-memory Git/disk adapter drives path restrictions without opening a delivery.
        from unittest.mock import patch
        from pathlib import Path
        from witness import Sources, PUBLIC, RUN, NAMES, PARTS
        rev = self.src.revision
        root = HERE/"virtual-only"
        stage, published = root/RUN, root/PUBLIC
        def files(p):
            if p == published:
                return [p/n for n in NAMES]
            if p == stage/"out":
                return [p/n for n in IDS]
            if p == stage/"out"/"001":
                return [p/n for n in PARTS]
            raise AssertionError("unexpected directory query")
        def fake(*args):
            if args[0] == "rev-parse":
                return root.as_posix().encode()
            if args[:2] == ("cat-file", "-t"):
                return b"commit"
            if args[0] == "diff-tree":
                return (PUBLIC+"/prediction.json\0").encode()
            if args[0] == "ls-tree":
                return b"".join(("100644 blob "+"a"*40+"\t"+n+"\0").encode() for n in NAMES)
            if args[:2] == ("cat-file", "blob"):
                return b"toy receipt"
            raise AssertionError("unexpected git operation")
        with patch.object(Sources, "git", side_effect=fake), patch("witness.plain", side_effect=lambda p: p), \
                patch.object(Path, "iterdir", files), patch("witness.read_only", return_value=b"toy receipt") as read:
            reader = Sources(stage, published, rev)
            self.assertEqual(reader.public("001.json"), reader.local("001", "receipt.json"))
            self.assertEqual(read.call_count, 2)
            with self.assertRaises(ValueError):
                reader.local("001", "job.json")
            with self.assertRaises(ValueError):
                reader.local("220", "maps.npz")
            with self.assertRaises(ValueError):
                reader.public("../001.json")
            with self.assertRaises(ValueError):
                Sources(stage/"out", published, rev)
            self.assertEqual(read.call_count, 2)
            read.return_value = b"altered"
            with self.assertRaises(ValueError):
                reader.public("001.json")

    def test_empty_usable_domain(self):
        a, counts = charts()
        a["joint_usable"][:] = False
        a["common"][:] = False
        counts["joint"] = counts["common"] = 0
        result = dict(counts=counts, chosen=peak(0, .88))
        details = audit_maps(a, result)
        self.assertEqual(details["above_coverage_not_usable"]["joint"], 121**2)
        s = self.src.stations[0]
        summary, table = station_data(s, True)
        missing, empty = station_data(s, False)
        summary["center"]["common"] = missing["center"]["common"]
        for w, blank in zip(summary["spots"], missing["spots"]):
            w.update(common=blank["common"], pressure=blank["pressure"])
        stats = observable(s, a, summary, empty)
        self.assertEqual(stats["valid_nodes"], 0)
        with self.assertRaises(ValueError):
            observable(s, a, summary, table)


if __name__ == "__main__":
    unittest.main()
