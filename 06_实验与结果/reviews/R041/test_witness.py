"""R041 in-memory small synthetic tests only. No actual station, camera or prediction reads."""
from copy import deepcopy
import io
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from identity import (HERE, IDS, MID, N, NAMES, decode, encode, manifest, np,
                      sha, specification, unpack)
from discs import Domain, RADIUS, bounds, disk, endpoint, observable, point, pressure_meta, sampled
from logic import E, S, adjacency, audit_maps, decide, directed, mode
from synthetic import Fixture, charts, decisions, pack, peak, station_data, toy_geometry
from witness import PARTS, Sources, examine, main, station_check
from support import Ledger
from horizontal import reconstruct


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
                           ("stereo", 1.), ("raw", 6.), ("prior", 4.), ("p_inverse", 2.503),
                           ("common6", False), ("p_direct_inside", False), ("traditional", np.nan)]:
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
        cls.src = Fixture(["ok", "no_overlap", "plane_support"])

    def test_entire_ledger(self):
        src = self.src
        report = examine(src, src.stations, src.job, src.expected)
        self.assertNotIn("approved", report)
        self.assertEqual(report["status"], "unapproved")
        self.assertEqual(report["n"], 3)
        self.assertEqual(report["phase_counts"], dict(mapped=1, initial=1, search=1))
        self.assertEqual(report["totals"], dict(frames=6, spots=15, same=12, cross=18, array_count=52,
                                                 valid_nodes=1445, total_nodes=4335))
        self.assertLess(report["max_pressure_error_m"], 1e-11)
        coverage = report["support"]["overall"]
        self.assertEqual(coverage["box6"], coverage["common"])
        self.assertEqual(coverage["common"]["same_mass_exact"], "1/3")
        self.assertEqual(coverage["common"]["cross_mass_exact"], "1/3")
        self.assertEqual(coverage["all"]["same_mass_exact"], "1")
        self.assertEqual(coverage["all"]["cross_mass_exact"], "1")
        self.assertEqual(report["reviews"][1]["bits"]["common"], "00000")
        self.assertEqual(report["failures"], {"002": "no_overlap", "003": "plane_support"})
        self.assertEqual(report["reviews"][0]["adjacency"]["common"]["east"], 121*120)
        print("SYNTHETIC", report["totals"], "pressure max m", report["max_pressure_error_m"])

    def test_cli_in_memory(self):
        src = self.src
        with patch("witness.roster", return_value=src.stations), patch("witness.Sources", return_value=src), \
                patch("witness.save_review") as output, patch("sys.stdout", new_callable=io.StringIO):
            main(["--job-sha256", src.job, "--prediction-sha256", src.expected,
                  "--out", str(HERE/"toy"/"out"), "--save-review"])
            self.assertEqual(decode(output.call_args.args[0])["n"], 3)
            with self.assertRaisesRegex(ValueError, "job mismatch"):
                main(["--job", "0"*64, "--expected", src.expected, "--stage", str(HERE/"toy")])
            output.assert_called_once()

    def test_unavailable_and_mixed_sparse(self):
        r = decisions("ok")
        fit = dict(n=21, supported=True, status="ok", quadrants=4, nearest_m=5., radius_m=100.,
                   residual_gap_m=1., median_abs_m=2., p75_abs_m=4., nmad_m=1.,
                   gradient_en=[0., 0.], line_med_px=.1)
        r["counts"] = {}
        r["sparse"] = dict(status="ok", support=21, height_m=35., interval_index=0, bias_px=.1,
                           row_bias_px=.1, comparison="conflict", strip_xy=[[50., 30.], [45., 32.]],
                           plane_fit=dict(fit, plane_intercept_m=35.),
                           diagnostics=dict(fits=[fit], selected_radius_m=100.))
        self.assertEqual(decide(r), "mapped")
        r["sparse"]["comparison"] = "consistent"
        with self.assertRaises(ValueError):
            decide(r)
        r["sparse"]["comparison"] = "conflict"
        r["chosen"] = r["modes"]["balanced"]["refined"][1]
        with self.assertRaisesRegex(ValueError, "substitution"):
            decide(r)

    def test_thresholds_and_veto(self):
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
        self.assertEqual(decide(r), "search")
        r["status"] = "ok"
        with self.assertRaises(ValueError):
            decide(r)
        r = decisions("local_competitor")
        rival = peak(320, .85)
        r.update(chosen=None, competitor_gap=.88-.85, refined_challengers=[rival], distinct_challengers=[rival])
        self.assertEqual(decide(r), "search")
        r["chosen"] = rival
        with self.assertRaises(ValueError):
            decide(r)
        r.update(status="unresolved_competition", chosen=None, refined_challengers=[None],
                 distinct_challengers=[], competitor_gap=None)
        self.assertEqual(decide(r), "search")

    def test_ledger_reordering_and_job(self):
        src = self.src
        raw = src.public("prediction.json")
        with self.assertRaises(ValueError):
            manifest(raw, "0"*64, src.job, src.stations)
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
                manifest(b, sha(b), m["job_sha256"], src.stations)

    def test_rehashed_corruptions(self):
        src = self.src
        rec = decode(src.public("prediction.json"))["records"][0]
        s = src.stations[0]
        raw = src.public("001.json")
        original = src.local("001", "pressure.npz")
        for change in ("dev", "spot_identity", "edge", "axis", "transpose", "node", "omission",
                       "crop", "wrong_disc", "direction", "margin", "gap", "bounds", "missing_box", "channels", "methods", "old_only", "weights", "last_node"):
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
            elif change == "methods":
                methods = r["binding"]["methods"]
                methods[-1], methods[-2] = methods[-2], methods[-1]
                r["signature"] = sha(encode(r["binding"]))
            elif change == "weights":
                r["same_edges"][0]["inv_weight"] += 1
            elif change == "old_only":
                w["common6"]["disc_m"] += [0., 0., 0., 0.]
            elif change == "last_node":
                tab["disc_m"][-1, 9, -1, -1] += 1e-3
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
            decide(out)
        with self.assertRaises(ValueError):
            unpack(*pack(charts()[0]), specification(False, s["position"]["point_keys"])["maps.npz"])

    def test_virtual_files(self):
        root = HERE/"virtual"/"out"
        public = HERE/"mirror"
        def inventory(p):
            if p in (root/"sealed", public):
                return [p/n for n in NAMES]
            if p == root:
                return [p/n for n in IDS+["sealed"]]
            if p == root/"001":
                return [p/n for n in PARTS]
            raise AssertionError("unexpected directory query")
        with patch("witness.plain", side_effect=lambda p: p), patch.object(Path, "iterdir", inventory), \
                patch("witness.read_only", return_value=b"toy") as read:
            src = Sources(root, public)
            self.assertEqual(src.public("001.json"), src.local("001", "receipt.json"))
            self.assertEqual(read.call_count, 3)
            with self.assertRaises(ValueError):
                src.local("001", "job.json")
            with self.assertRaises(ValueError):
                src.local("437", "maps.npz")
            with self.assertRaises(ValueError):
                src.public("../001.json")
            with self.assertRaises(ValueError):
                Sources(root.parent)
            self.assertEqual(read.call_count, 3)
            read.side_effect = [b"A", b"B"]
            with self.assertRaisesRegex(ValueError, "published"):
                src.public("prediction.json")

    def test_empty_usable_domain(self):
        a, counts = charts()
        a["joint_usable"][:] = False
        a["common"][:] = False
        a["common6"][:] = False
        counts["joint"] = counts["common"] = 0
        result = dict(counts=counts, chosen=peak(0, .88))
        details = audit_maps(a, result)
        self.assertEqual(details["above_coverage_not_usable"]["joint"], 121**2)
        s = self.src.stations[0]
        summary, table = station_data(s, True)
        missing, empty = station_data(s, False)
        summary["center"]["common6"] = missing["center"]["common6"]
        summary["center"]["common"] = missing["center"]["common"]
        for w, blank in zip(summary["spots"], missing["spots"]):
            w.update(common6=blank["common6"], common=blank["common"], pressure=blank["pressure"])
        stats, flags = observable(s, a, summary, empty)
        self.assertEqual(stats["valid_nodes"], 0)
        with self.assertRaises(ValueError):
            observable(s, a, summary, table)


    def test_geometry_injections(self):
        for change in ("clock", "skip", "den", "angle", "missing", "orient", "pressure"):
            windows, spots, edges = toy_geometry(2)
            if change == "clock":
                spots[-1]["clock_key"] = spots[-2]["clock_key"]
            elif change == "skip":
                for s in spots[3:5]:
                    s["utc"] = "2030-01-01T00:00:00.05000000"
            elif change == "den":
                edges[-1]["weight_denominator"] *= 2
            elif change == "angle":
                edges[-1]["bin15"] = (edges[-1]["bin15"]+1) % 12
            elif change == "orient":
                e = edges[0]
                e["a"], e["b"] = e["b"], e["a"]
            elif change == "pressure":
                spots[0]["lat_n"] -= .01
            else:
                edges.pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconstruct(windows, spots, edges)

    def test_unequal_mass_and_shared_endpoints(self):
        station, = reconstruct(*toy_geometry(1))
        keys = list(station["beams"])
        full, narrow = set(keys), set(keys[1:])
        masks = dict(fixed=full, common6=full, common=narrow)
        for r in ("3", "6"):
            for k in ("nodes", "circle", "box"):
                masks[k+r] = narrow
        ledger = Ledger()
        ledger.add(station, masks)
        summary = ledger.finish()["overall"]
        lost = summary["lost_6_to_10"]
        self.assertEqual((lost["beams"], lost["same"], lost["cross"]), (1, 2, 2))
        self.assertNotEqual(lost["same_mass"], lost["same"]/summary["all"]["same"])
        for k in ("same_mass", "cross_mass"):
            self.assertAlmostEqual(summary["common"][k]+lost[k], 1.)
        masks["common6"] = set(keys[:-1])
        with self.assertRaises(ValueError):
            Ledger().add(station, masks)

    def test_fold_loss_by_extra_channel_only(self):
        a, counts = charts()
        a["slopes"][1, MID, MID, 0] = 1.13
        # Single displaced point folds the two cells on its east side in view 2.
        cut = np.s_[MID-1:MID+2, MID:MID+2]
        a["p_inverse_inside"][cut] = False
        a["common"][cut] = False
        counts["common"] -= 6
        result = dict(chosen=peak(0, .88), counts=counts)
        detail = audit_maps(a, result)
        self.assertEqual(detail["lost_cells"], 6)
        self.assertEqual(detail["lost_by_method"]["p_inverse"], 6)
        self.assertEqual(detail["reversed_cells"]["p_inverse"], 2)
        self.assertEqual(adjacency(a["common6"])["east"]-adjacency(a["common"])["east"], 9)
        a["common6"][cut] = False
        with self.assertRaisesRegex(ValueError, "shared domains"):
            audit_maps(a, result)

    def test_lost_center_cell_point_policy(self):
        a, _ = charts()
        st = self.src.stations[0]
        report, table = station_data(st, True)
        # The center has a different point policy from a beam. Neighboring holes
        # can kill its disk, but a valid center node still has a point estimate.
        for field in ("common", "common6", "fixed"):
            a[field][MID, MID+1] = False
            summary = report["center"][field]
            summary.update(n=121**2-1, fraction=(121**2-1)/N**2,
                           disc_m=[None]*len(summary["point_m"]))
        mask = Domain(a["common"])
        for row in report["spots"]:
            d = mask.distance(np.array(row["es_m"]))
            for field in ("common", "common6", "fixed"):
                row[field]["clearance_m"] = d
            for radius in ("3", "6"):
                row["pressure"][radius]["circle_margin_m"] = d-2.5-int(radius)
        observable(st, a, report, table)
        report["center"]["common"]["point_m"] = [None]*10
        with self.assertRaises(ValueError):
            observable(st, a, report, table)



    def test_resealed_map_and_order(self):
        # Replace archive and both receipts and update the ledger and its external
        # digest as well. An internal contradiction must survive re-sealing.
        for fault in ("map", "wrong_disc", "method", "strip_conflict"):
            src = Fixture(["ok", "no_overlap"])
            k = "002" if fault == "strip_conflict" else "001"
            m = decode(src.public("prediction.json"))
            r = decode(src.public(k+".json"))
            if fault == "map":
                grids, _ = charts()
                grids["p_gs_inside"][80, 80] = False
                raw, desc = pack(grids)
                r["files"]["maps.npz"] = desc
                src.local_data[k]["maps.npz"] = raw
            elif fault == "method":
                r["binding"]["methods"].reverse()
                r["signature"] = sha(encode(r["binding"]))
            elif fault == "wrong_disc":
                r["spots"][0]["common6"]["disc_m"][4] += .1
            else:
                r["sensor"]["strip_sha256"][0] = "f"*64
            blob = encode(r)
            src.local_data[k]["receipt.json"] = src.public_data[k+".json"] = blob
            m["records"][int(k)-1]["receipt_sha256"] = sha(blob)
            src.public_data["prediction.json"] = encode(m)
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "window "+k):
                examine(src, src.stations, src.job, sha(encode(m)))

    def test_catalog_adapter_with_toy_rows_only(self):
        import csv
        from horizontal import roster
        from identity import GEO, PINS
        responses, files = [], {}
        for path, records in zip(GEO, toy_geometry(2), strict=True):
            f = io.StringIO()
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
            responses.append(f.getvalue().encode())
            files[path] = sha(responses[-1])
        with patch("horizontal.subprocess.check_output", side_effect=responses) as git, \
                patch.dict(PINS["files"], files):
            with self.assertRaisesRegex(ValueError, "frozen denominator"):
                roster()
            self.assertEqual([call.args[0][-1] for call in git.call_args_list],
                             [PINS["image"]+":"+path for path in GEO])

    def test_grid_and_missing_adjacency(self):
        m = np.ones((N, N), bool)
        self.assertEqual(adjacency(m), dict(nodes=N*N, east=N*(N-1), south=N*(N-1),
                                            nw_se=(N-1)**2, ne_sw=(N-1)**2, full_cells=(N-1)**2))
        m[0, 0] = False
        self.assertEqual(adjacency(m)["full_cells"], (N-1)**2-1)
        self.assertEqual(adjacency(m)["ne_sw"], (N-1)**2)
        self.assertEqual(adjacency(m)["east"], N*(N-1)-1)
        region = Domain(m)
        sample = endpoint(np.ones((10, N, N)), region, np.array([93.5, 0.]))
        self.assertEqual(sample["reason"], "edge")
        self.assertTrue(sample["point_full"] and not sample["disc_full"])

    def test_double_search_veto(self):
        r = decisions("conflict")
        for field in ("raw_challengers", "refined_challengers", "distinct_challengers", "competitor_gap"):
            del r[field]
        r["chosen"] = None
        a = r["modes"]["intensity"] = deepcopy(r["modes"]["balanced"])
        a["refined"][0]["height_m"] = -48.
        a["coarse"][0]["height_m"] = -48.
        a["edge_m"] = 272.
        self.assertEqual(decide(r), "search")
        r["chosen"] = r["modes"]["balanced"]["refined"][0]
        with self.assertRaisesRegex(ValueError, "substitution"):
            decide(r)

    def test_reject_unknown_asset_and_duplicate_json(self):
        with self.assertRaises(ValueError):
            decode(b'{\n  "x": 1,\n  "x": 2\n}\n')
        src = self.src
        index = decode(src.public("prediction.json"))
        index["job"]["assets"]["toy/right.IMG"] = "a"*64
        ident = index["job_sha256"] = sha(encode(index["job"]))
        with self.assertRaisesRegex(ValueError, "asset pair"):
            manifest(encode(index), sha(encode(index)), ident, src.stations)


if __name__ == "__main__":
    unittest.main(verbosity=2)
