"""Public integration checks for E077. No dense observations or training calls."""
from argparse import Namespace
import csv
import json
from math import nextafter
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"05_算法代码/ellipsoid_gs")]
import lunar
import archive77

HOME = lunar.RECORDS/"E077"
CLAIM = lunar.EX/"claims/C082.json"
ROLES = ("keepA", "keepB", "plane_joint", "plane_stable", "thin_joint", "thin_stable")
DETAIL = ("fine", "edge_fine")
EPS = 1e-8


def request(out, command="reproduce"):
    return lunar.experiment(Namespace(id="E077", out=out, command=command))


class Registration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = lunar.verify_record(HOME)
        cls.s = lunar.read_json(HOME/"summary.json")
        with (HOME/"trials.csv").open(encoding="utf8", newline="") as f:
            cls.table = {(r["kind"], r["method"], r["scope"], r["part"]): r
                         for r in csv.DictReader(f) if r["band"] == "pooled"}

    def test_project_and_claim(self):
        task, = (t for t in lunar.read_plan()["tasks"] if t["id"] == "E077")
        self.assertEqual((task["check"], task["depends"]), ("reproduce", ["E073", "E076"]))
        self.assertEqual(ROOT/task["evidence"], HOME/"manifest.json")
        self.assertEqual((self.meta["rows"], len(self.meta["inputs"]), len(self.table)), (1452, 67, 1452))
        self.assertEqual(lunar.read_json(lunar.development_protocol("E077"))["roles"],
                         {"development": ["POLAR-11-A_30"]})
        c = lunar.read_json(CLAIM)
        self.assertEqual((c["id"], c["kind"], self.s["split"]), ("C082", "observation", "development"))
        self.assertEqual(len(c["checks"]), 19)
        self.assertEqual(len({tuple(check["path"]) for check in c["checks"]}), 19)
        zero = set()
        for check in c["checks"]:
            self.assertEqual(check["run"], "E077")
            value = self.s
            for part in check["path"]:
                value = value[part]
            expected = check["value"]
            if type(expected) is int and expected == 0:
                self.assertEqual(check["path"][:-1], ["comparisons", "plane_joint_vs_plane_stable", "gains_mm"])
                self.assertIs(type(value), float)
                zero.add(check["path"][-1])
            else:
                self.assertIs(type(value), type(expected))
            self.assertEqual(value, expected)
        self.assertEqual(zero, {"fine", "edge_fine", "main_raw", "tt_raw", "relief"})
        self.assertTrue(self.s["action"]["passed"])
        self.assertFalse(self.s["comparisons"]["plane_joint_vs_plane_legacy"]["passed"])

    def test_two_keeps_each_block(self):
        lock = lunar.read_json(HOME/"predictions.json")
        receipt = lunar.read_json(lunar.EX/"reviews/R385/execution.json")
        self.assertIs(lock["stopped"], False)
        self.assertEqual((len(lock["blocks"]), receipt["physical_runs"]), (8, 48))
        self.assertEqual(lock["mapping"], {r: r for r in ROLES})
        self.assertEqual(set(receipt["runs"]), {f"b{i}_{r}" for r in ROLES for i in range(8)})
        for i in range(8):
            order = list(ROLES)
            random.Random(77100+i).shuffle(order)
            self.assertEqual(order, lock["blocks"][i]["order"])
            self.assertEqual(order, receipt["orders"][i])
            for pos, role in enumerate(order, 1):
                self.assertEqual(receipt["runs"][f"b{i}_{role}"]["position"], pos)
        for key, unique in (("init.npz", 1), ("trace.npz", 16), ("final_view.npz", 16)):
            hashes = {lock["files"][f"b{i}_{r}/{key}"] for i in range(8) for r in ROLES[:2]}
            self.assertEqual(len(hashes), unique)

    def test_independent_drift_and_choice(self):
        def mae(i, role, k):
            return float(self.table["score", f"b{i}_{role}", k, "all"]["complete_mae_mm"])
        better = {}
        for k in DETAIL:
            controls = [(mae(i, "keepA", k), mae(i, "keepB", k)) for i in range(8)]
            better[k] = [a < b for a, b in controls]
            drift = [abs(a-b) for a, b in controls]
            self.assertEqual(drift, self.s["drift_mm"][k]["blocks"])
            self.assertEqual(max(drift), self.s["drift_mm"][k]["maximum"])
            for group in ("vs_keeps", "vs_stable"):
                for name, data in self.s[group].items():
                    two = group == "vs_keeps"
                    role = name if two else name+"_joint"
                    diffs = [(min(pair) if two else mae(i, name+"_stable", k))-mae(i, role, k)
                             for i, pair in enumerate(controls)]
                    self.assertEqual(diffs, data["gain_mm"][k]["blocks"])
                    ids = [i for i, d in enumerate(diffs) if d > max(drift)+EPS]
                    self.assertEqual(ids, data["above_noise"][k])
                    self.assertEqual(data["accepted_blocks"], [])
                    self.assertIs(data["passed"], False)
        self.assertEqual([i for i, (a, b) in enumerate(zip(*better.values())) if a != b],
                         [0, 1, 2, 3, 5, 6])

    def test_independent_protections(self):
        # Recompute from the public rows, without using archive76.verdict.
        def score(role, area):
            return self.table["score", role, area, "all"]

        passed = set()
        self.assertEqual(len(self.s["comparisons"]), 157)
        for key, item in self.s["comparisons"].items():
            a, b = key.split("_vs_")
            failed = set()
            for metric in ("fine", "edge_fine", "relief", "tt_raw", "main_raw", "tt_cap", "main_cap"):
                area = metric.split("_")[0] if metric.endswith(("_raw", "_cap")) else metric
                col = "capped_mm" if metric == "relief" or metric.endswith("_cap") else "complete_mae_mm"
                left, right = (score(role, area)[col] for role in (a, b))
                gain = float(right)-float(left) if left and right else None
                self.assertEqual(gain, item["gains_mm"][metric])
                if gain is None or (gain <= EPS if metric in DETAIL else gain < -EPS):
                    failed.add(metric)
            for area in ("tt", "main"):
                u, v = score(a, area), score(b, area)
                pair = self.table["pair", a, area, b]
                if int(u["missing"]) or int(v["missing"]):
                    failed.add(area+"_complete")
                if int(u["gt1_answered"]) > int(v["gt1_answered"]):
                    failed.add(area+"_bad")
                if int(pair["introduced_gt1m"]) or int(pair["new_gt1m"]):
                    failed.add(area+"_new")
            if int(score(a, "fine")["fine_hits"]) < int(score(b, "fine")["fine_hits"]):
                failed.add("fine_hits")
            self.assertEqual(failed, set(item["failed"]), key)
            self.assertIs(item["passed"], not failed, key)
            if not failed:
                passed.add(key)
        self.assertEqual(passed, {"b6_thin_joint_vs_b6_thin_stable", "plane_local3_vs_plane_legacy",
                                  "thin_local3_vs_thin_legacy"})

    def test_strict_and_missing(self):
        self.assertEqual(archive77.EPS, EPS)
        self.assertEqual(archive77.delta_test([EPS, 1.], 0.), (EPS, False))
        self.assertTrue(archive77.delta_test([nextafter(EPS, 1.)], 0.)[1])
        self.assertEqual(archive77.delta_test([1., None], 0.), (None, False))
        self.assertEqual(archive77.delta_test([1.], None), (None, False))
        for fam in ("plane", "thin"):
            q = self.s["comparisons"][f"{fam}_joint_vs_{fam}_stable"]
            self.assertTrue(all(type(v) is float and v == 0. for v in q["gains_mm"].values()))
            self.assertEqual(set(q["failed"]), set(DETAIL))
        missing = 0
        for (kind, _, _, _), r in self.table.items():
            if kind in ("score", "half"):
                self.assertEqual(int(r["fail"]), int(r["missing"])+int(r["gt1_answered"]))
                absent = int(r["missing"]) > 0
                self.assertEqual(r["complete_mae_mm"] == "", absent)
                missing += absent
        self.assertEqual(missing, 302)

    def test_isolated_replay(self):
        local = ROOT/"local"
        local.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=local) as tmp:
            out = Path(tmp)/"copy"
            self.assertEqual(request(out), 0)
            self.assertEqual({p.name: lunar.digest(p) for p in out.iterdir()}, self.meta["outputs"])
            with self.assertRaisesRegex(ValueError, "fresh directory"):
                request(out)
            for bad in self.meta["outputs"]:
                dest = Path(tmp)/bad
                def altered(*args, **kwargs):
                    dest.mkdir()
                    for filename in self.meta["outputs"]:
                        data = (HOME/filename).read_bytes()
                        (dest/filename).write_bytes(data + (b"\n" if filename == bad else b""))
                with patch.object(lunar.subprocess, "run", altered), self.assertRaisesRegex(ValueError, "mismatch"):
                    request(dest)

    def test_fail_before_dispatch(self):
        original = Path.read_bytes
        with patch.object(lunar.subprocess, "run") as run:
            for out, cmd in (("local/no", "run"), (None, "reproduce"), ("local/../records", "reproduce"),
                             ("local/worktrees/no", "reproduce"), ("local/observations/no", "reproduce")):
                with self.assertRaises(ValueError):
                    request(out, cmd)
            source = "05_算法代码/ellipsoid_gs/archive77.py"
            for bad in (CLAIM, ROOT/source, HOME/"manifest.json", HOME/"predictions.json",
                        HOME/"trials.csv", HOME/"summary.json", lunar.EX/"protocols/E077.json",
                        lunar.EX/"reviews/R385/execution.json", lunar.EX/"reviews/R385/raw_480.csv"):
                def change(p):
                    data = original(p)
                    if p != bad:
                        return data
                    if p == CLAIM:
                        obj = json.loads(data)
                        obj["checks"].pop()
                    elif p == HOME/"manifest.json":
                        obj = json.loads(data)
                        del obj["inputs"][source]
                    else:
                        return data+b"\n"
                    return json.dumps(obj).encode()
                with patch.object(Path, "read_bytes", change), self.assertRaisesRegex(ValueError, "E077: .*changed"):
                    request("local/no")
            run.assert_not_called()


if __name__ == "__main__":
    main(verbosity=2)
