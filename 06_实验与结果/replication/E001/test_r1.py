"""无训练、无外部缓存的故障注入与公开表自检。"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from inputs import (Case, GRIDS, HERE, LOCAL, STREAM, csv_bytes, index_unique, input_stamp,
                    json_bytes, load_design, np, plan, scenes, sha, verify_fit)
from audit import inventory, primary_rows, save_diagnostic, summary
from legacy import reconstruct, rows_for
from measure import GROUPS, METHOD, assess, geometry


class Injection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, run = load_design()
        cls.sig = run["cache_signature"]
        cls.case = Case(3, "wide", 8, "P", 11)
        p, cls.images = scenes(cls.cfg, cls.case)
        cls.truth, cls.center = p.ground(), p.center
        _, cls.bottom, cls.rim, _ = geometry(cls.cfg, cls.center, 8)

    def setUp(self):
        self.z = {code: self.truth.copy() for code in METHOD}

    def score(self):
        return assess(self.cfg, self.case, self.center, self.truth, self.z)

    def test_baseline_hole_at_threshold(self):
        # 使用开发纹理的实际坑区，预测是人为构造的。高斯三法先只保留 9/12。
        points = np.argwhere(self.bottom)
        self.assertEqual(len(points), 12)
        self.z["A"][self.bottom] += .375
        self.z["B"][self.bottom] += .125
        for k in "ABC":
            self.z[k][tuple(points[:3].T)] = np.nan
        before = self.score()
        self.assertEqual(before.domain("ABCSZ")["depth_status"], "ok")
        self.z["S"][tuple(points[3])] = np.nan
        after = self.score()
        self.assertEqual(after.domain("AB"), before.domain("AB"))
        self.assertEqual(after.domain("AB")["n_floor"], 9)
        for k in "AB":
            self.assertEqual(after.metric("AB", k), before.metric("AB", k))
        self.assertAlmostEqual(after.metric("AB", "B")["depth_ae_m"] -
                               after.metric("AB", "A")["depth_ae_m"], -.25)
        for key in ("AS", "BS", "ABS", "ABCSZ"):
            self.assertEqual(after.domain(key)["n_floor"], 8)
            self.assertEqual(after.domain(key)["depth_status"], "floor_low")
            self.assertIsNone(after.domain(key)["truth_m"])
        self.assertEqual(after.domain("ABZ")["depth_status"], "ok")
        self.assertEqual(after.domain("S")["n_surface"], 2303)
        self.assertEqual(after.domain("S")["n_slope"], 2111)
        self.assertEqual(after.domain("S")["slope_total"], 2116)

    def test_single_method_empty_and_strict_json(self):
        from lunargs.sweep import estimate
        self.z["S"] = estimate(np.zeros_like(self.images), self.cfg["views"]["wide"],
                               self.cfg["gsd_m"], self.cfg["stereo"])
        s = self.score()
        for key in ("S", "AS", "BS", "ABCSZ"):
            d = s.domain(key)
            self.assertEqual((d["n_surface"], d["surface_total"]), (0, 2304))
            self.assertEqual((d["n_slope"], d["slope_total"]), (0, 2116))
            self.assertEqual(d["depth_status"], "floor_low+rim_low")
            self.assertEqual(d["surface_status"], "empty_surface")
            self.assertEqual(d["slope_status"], "no_valid_cross")
            for k in ("mae_m", "slope_mae_deg", "depth_m", "edge_fraction"):
                self.assertIsNone(s.metric(key, "S")[k])
        self.assertEqual(s.domain("AB")["n_surface"], 2304)
        self.assertEqual(s.metric("AB", "B")["depth_ae_m"], 0)
        self.assertIsNone(json.loads(json_bytes(s.metric("S", "S")))["mae_m"])
        rows = list(rows_for(self.case, s))
        self.assertNotIn(b"nan", csv_bytes(rows).lower())
        summary_old = reconstruct(self.cfg, rows)
        self.assertIsNone(json.loads(json_bytes(summary_old))["primary"])
        LOCAL.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=LOCAL) as folder:
            save_diagnostic(summary_old, list(s.supports.values()), list(s.values.values()),
                            "injected", Path(folder))
            disk = json.loads((Path(folder) / "incomplete.json").read_bytes())
            self.assertEqual(disk["supports"][s.ids["S"] - 1]["slope_status"], "no_valid_cross")
            self.assertIsNone(disk["summary"]["primary"])

    def test_all_empty_and_rim_failure(self):
        self.z["B"][self.rim] = np.nan
        s = self.score()
        self.assertEqual(s.domain("AB")["depth_status"], "rim_low")
        for z in self.z.values():
            z[:] = np.nan
        s = self.score()
        self.assertTrue(all(s.domain(g)["surface_coverage"] == 0 for g in GROUPS))
        self.assertTrue(all(v["rmse_m"] is None for v in s.values.values()))
        json_bytes([*s.supports.values(), *s.values.values()])

    def test_reordered_keys(self):
        ordered = json.loads(json.dumps(self.cfg, sort_keys=True))
        self.assertNotEqual(list(ordered["views"]), list(self.cfg["views"]))
        self.assertEqual(list(plan(ordered)), list(plan(self.cfg)))
        for v in STREAM:
            c = self.case._replace(views=v)
            _, a = scenes(self.cfg, c)
            _, b = scenes(ordered, c)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(input_stamp(self.cfg, c, a, self.sig),
                             input_stamp(ordered, c, b, self.sig))

    def test_reuse_rejects_wrong_signature_case_pixels_and_results(self):
        images = self.images
        saved = dict(case=self.case.tag, signature=self.sig, images=images.copy(),
                     fitted=images.copy(), **{k: np.zeros_like(images[0]) for k in GRIDS})

        def check(data, pin=None):
            return verify_fit(self.cfg, self.case, self.sig, images, data, pin)

        stamp = check(saved)
        with self.assertRaisesRegex(ValueError, "旧签名"):
            check(dict(saved, signature="0"*64))
        with self.assertRaisesRegex(ValueError, "案例号"):
            check(dict(saved, case="t3_wide_d8_P_f41"))
        with self.assertRaisesRegex(ValueError, "input_signature"):
            check(saved, dict(stamp, input_signature="0"*64))
        altered = images.copy()
        altered[0, 0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "输入图像"):
            check(dict(saved, images=altered))
        with self.assertRaisesRegex(ValueError, "outputs_sha256"):
            check(dict(saved, fitted=altered), stamp)

    def test_duplicate_keys_and_partial_plan(self):
        jobs = plan(self.cfg)
        c = next(c for c in jobs.values() if (c.views, c.kind) == ("wide", "P"))
        path = Path(c.tag+".npz")
        with self.assertRaisesRegex(ValueError, "重复键"):
            inventory(jobs, [path, path])
        with self.assertRaisesRegex(ValueError, "计划外"):
            inventory(jobs, [Path("unknown.npz")])
        p, _ = scenes(self.cfg, c)
        z = p.ground()
        s = assess(self.cfg, c, p.center, z, dict.fromkeys(METHOD, z))
        rows = list(rows_for(c, s))
        self.assertEqual(reconstruct(self.cfg, rows)["n_fits"], 1)
        with self.assertRaisesRegex(ValueError, "重复键"):
            reconstruct(self.cfg, rows + [dict(rows[1], depth_ae_m=.7)])
        states = {k.tag: "ok" if f else "missing_cache" for k, f in inventory(jobs, [path])}
        results = {c.tag: s}
        primary = primary_rows(self.cfg, jobs.values(), results, states)
        v = summary(self.cfg, jobs, states, results, primary)
        self.assertEqual((v["planned"], v["arrived"], v["missing_files"]), (336, 1, 335))
        self.assertEqual(len(primary), 24)
        self.assertIsNone(v["primary"]["full_design_delta_m"])
        self.assertEqual(v["primary"]["measured"], 1)
        states[c.tag] = "failed_fit"
        failures = primary_rows(self.cfg, jobs.values(), {}, states)
        f = summary(self.cfg, jobs, states, {}, failures)
        self.assertEqual((f["fit_failures"], f["verified_fits"]), (1, 0))
        self.assertEqual(f["support_by_group"]["AB"]["depth_failures"], 0)
        self.assertIsNone(f["primary"]["measured_only_delta_m"])
        json_bytes(f)


class Tables(unittest.TestCase):
    def test_links_hashes_and_weights(self):
        s = json.loads((HERE / "summary.json").read_bytes())
        for name, digest in s["source_sha256"].items():
            self.assertEqual(sha((HERE / name).read_bytes()), digest)
        tables = {}
        for name, meta in s["tables"].items():
            path = HERE / name
            self.assertEqual(sha(path.read_bytes()), meta["sha256"])
            with path.open(encoding="utf8", newline="") as f:
                tables[name] = list(csv.DictReader(f))
            self.assertEqual(len(tables[name]), meta["rows"])
        cases = index_unique(tables["cases.csv"], lambda r: r["case"])
        domains = index_unique(tables["supports.csv"], lambda r: (r["case"], r["support"]))
        scores = index_unique(tables["scores.csv"], lambda r: (r["case"], r["support"], r["method"]))
        self.assertEqual(cases.keys(), plan(load_design()[0]).keys())
        for tag, r in cases.items():
            for group in GROUPS:
                d = domains[tag, r[group]]
                self.assertEqual((d["surface_total"], d["slope_total"]), ("2304", "2116"))
                for code in group:
                    metric = scores[tag, r[group], METHOD[code]]
                    self.assertEqual(bool(metric["depth_m"]), d["depth_status"] == "ok")
        field = json.loads((HERE / "field.json").read_bytes())
        row = cases[field["case"]]
        self.assertEqual(row["outputs_sha256"], field["direct_sha256"])
        self.assertEqual(domains[row["case"], row["AB"]]["mask_sha256"], field["valid_target_sha256"])
        primary = tables["primary.csv"]
        self.assertEqual(len(primary), 24)
        for key, label in (("actual_weight", "primary"), ("strict_weight", "strict")):
            active = [r for r in primary if float(r[key])]
            self.assertEqual(len(active), s[label]["measured"])
            self.assertAlmostEqual(sum(float(r[key]) for r in active), 1)
            effect = sum(float(r[key])*float(r["delta_m"]) for r in active)
            self.assertAlmostEqual(effect, s[label]["measured_only_delta_m"], places=14)
            self.assertIsNone(s[label]["full_design_delta_m"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
