"""E075、E076 公开回放的共同验收。禁止调用训练或密集计分。"""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
import lunar


# claim, claim paths, inputs, CSV rows, direct dependencies
STUDIES = {
    "E075": ("C080", 23, 48, 2535, ["E073", "E074"]),
    "E076": ("C081", 65, 40, 2154, ["E073"]),
}


def request(study, out, command="reproduce"):
    return lunar.experiment(Namespace(id=study, command=command, out=out))


def pooled(study):
    with (lunar.RECORDS/study/"trials.csv").open(encoding="utf8", newline="") as f:
        return {(x["kind"], x["method"], x["scope"], x["part"]): x
                for x in csv.DictReader(f) if x["band"] == "pooled"}


class Integration(TestCase):
    def test_records_and_claims(self):
        project = lunar.read_plan()
        milestone, = (v for v in project["milestones"] if v["id"] == "v0.26")
        self.assertEqual(milestone["goal"], "同像场的配对判决与完整场重定位")
        for study, (cid, n, inputs, rows, deps) in STUDIES.items():
            rec = lunar.RECORDS/study
            task, = (t for t in project["tasks"] if t["id"] == study)
            self.assertEqual((task["state"], task["check"], task["depends"]), ("verified", "reproduce", deps))
            self.assertEqual(ROOT/task["evidence"], rec/"manifest.json")
            manifest = lunar.verify_record(rec)
            self.assertEqual((len(manifest["inputs"]), manifest["rows"]), (inputs, rows))
            claim = lunar.read_json(lunar.EX/"claims"/(cid+".json"))
            summary = lunar.read_json(rec/"summary.json")
            protocol = lunar.read_json(lunar.development_protocol(study))
            self.assertEqual(protocol["roles"], {"development": ["POLAR-11-A_30"]})
            self.assertEqual((summary["id"], summary["split"], summary["bound_m"]), (study, "development", None))
            self.assertEqual((claim["id"], claim["kind"], len(claim["checks"])), (cid, "observation", n))
            self.assertEqual(len({tuple(c["path"]) for c in claim["checks"]}), n)
            for c in claim["checks"]:
                self.assertEqual(c["run"], study)
                value = summary
                for k in c["path"]:
                    value = value[k]
                self.assertIs(type(value), type(c["value"]))
                self.assertEqual(value, c["value"])

    def test_real_replays_and_overwrite(self):
        local = ROOT/"local"
        local.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=local) as td:
            for study in STUDIES:
                out = Path(td)/study
                self.assertEqual(request(study, out), 0)
                expected = lunar.read_json(lunar.RECORDS/study/"manifest.json")["outputs"]
                self.assertEqual({f.name: lunar.digest(f) for f in out.iterdir()}, expected)
                with self.assertRaisesRegex(ValueError, "fresh directory"):
                    request(study, out)

    def test_denied_dispatch(self):
        with patch.object(lunar.subprocess, "run") as run:
            for study in STUDIES:
                for p in ("local", "local/../tools/new", "local/worktrees/new", "local/observations/new",
                          "local/external/new", "local/thesis/new", "local/05_私人记录/new", "tools/new"):
                    with self.subTest(study=study, path=p), self.assertRaisesRegex(ValueError, "fresh directory"):
                        request(study, p)
                for command, out in (("run", "local/new"), ("reproduce", None)):
                    with self.assertRaisesRegex(ValueError, "use reproduce"):
                        request(study, out, command)
            run.assert_not_called()

    def test_changed_or_omitted_inputs(self):
        original, exists = Path.read_bytes, Path.is_file
        for study, (cid, *_) in STUDIES.items():
            rec = lunar.RECORDS/study
            claim = lunar.EX/"claims"/(cid+".json")
            source = "05_算法代码/ellipsoid_gs/archive"+study[-2:]+".py"
            with patch.object(Path, "is_file", lambda p: p != claim and exists(p)):
                with self.assertRaisesRegex(ValueError, cid):
                    lunar.verify_record(rec)
            for bad in (rec/"manifest.json", claim, ROOT/source, rec/"predictions.json",
                        rec/"summary.json", rec/"trials.csv", lunar.EX/"protocols"/(study+".json")):
                def changed(p):
                    raw = original(p)
                    if p != bad:
                        return raw
                    if p == claim:
                        data = json.loads(raw)
                        data["checks"].pop()
                    elif p.name == "manifest.json":
                        data = json.loads(raw)
                        del data["inputs"][source]
                    else:
                        return raw + b" "
                    return json.dumps(data).encode()
                with self.subTest(study=study, name=bad.name), patch.object(Path, "read_bytes", changed), \
                        patch.object(lunar.subprocess, "run") as run:
                    with self.assertRaisesRegex(ValueError, study+": .*changed"):
                        request(study, "local/should-not-run")
                    run.assert_not_called()

    def test_post_run_byte_drift(self):
        local = ROOT/"local"
        local.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=local) as td:
            for study in STUDIES:
                for bad in ("trials.csv", "summary.json"):
                    dest = Path(td)/study/bad
                    def faulty(*args, **kwargs):
                        dest.mkdir(parents=True)
                        for file in ("trials.csv", "summary.json"):
                            data = (lunar.RECORDS/study/file).read_bytes()
                            (dest/file).write_bytes(data + (b"\n" if file == bad else b""))
                    with patch.object(lunar.subprocess, "run", faulty):
                        with self.assertRaisesRegex(ValueError, study+": replay mismatch in "+bad):
                            request(study, dest)

    def test_075_forecast_and_support(self):
        rows = pooled("E075")
        s = lunar.read_json(lunar.RECORDS/"E075/summary.json")
        action = rows["movement", "trained__flip", "usable", "all"]
        self.assertEqual((int(action["swap"]), int(action["n"])), (49945, 454755))
        self.assertEqual(s["prediction_one"]["pass_one"], 100*int(action["swap"]) >= int(action["n"]))
        self.assertEqual(s["prediction_one"], lunar.read_json(lunar.RECORDS/"E075/predictions.json")["prediction_one"])
        self.assertTrue(s["geometry"]["ordered"]["passed"] and s["primary_geometry_pass"])
        self.assertFalse(s["negative_forecast_supported"])
        self.assertFalse(s["trained_advantage_screen"])
        self.assertFalse(any(s["geometry"][k]["passed"] for k in ("thin", "median", "zero", "photo")))
        # Fixed denominator. A positive net for the crop control hides a negative shared contribution.
        pair = rows["pair", "trained", "relief", "original"]
        self.assertEqual((int(pair["both"]), int(pair["added"]), int(pair["n"])), (416283, 154321, 570604))
        self.assertTrue(float(pair["paired_gain_mm"]) < 0 < float(pair["gain_mm"]))
        self.assertIsNone(s["cases"]["original"]["main"]["complete_mae_mm"])

    def test_076_comparators_and_missing(self):
        rows = pooled("E076")
        s = lunar.read_json(lunar.RECORDS/"E076/summary.json")
        a = s["action"]
        self.assertEqual((a["moved"], a["n"]), (105, 13580))
        self.assertEqual(100*a["moved"] >= a["n"], a["at_least_one_percent"])
        self.assertFalse(a["passed"])
        self.assertTrue(a["changed_left"])
        for key, n in (("left_vs_keep", 44120), ("left_vs_base", 44123)):
            self.assertEqual(a[key], {"both": 458836, "above_0_1_mm": n})
        for stage in ("init", "final"):
            for arm in ("volume", "repeat"):
                for other in ("keep", "window", "plane", "thin", "sheet", "image"):
                    name = f"{arm}_{stage}_vs_{other}_{stage}"
                    self.assertFalse(s["comparisons"][name]["passed"])
        self.assertFalse(any(r["stable"] for r in s["stability"].values()))
        self.assertFalse(s["volume_specific"])
        full, half = (rows[k, "volume_final", "tt", "all"] for k in ("score", "half"))
        self.assertEqual(int(full["n"]), int(half["n"]))
        self.assertEqual((int(full["missing"]), int(half["missing"])), (0, 3076))
        self.assertEqual(half["complete_mae_mm"], "")
        self.assertLess(float(half["conditional_mae_mm"]), float(half["capped_mm"]))


if __name__ == "__main__":
    main(verbosity=2)
