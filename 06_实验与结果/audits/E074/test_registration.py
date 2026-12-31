"""E074 统一入口回归。只用公开记录，损坏仅在进程内模拟。"""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
import lunar

REC = lunar.RECORDS/"E074"
CLAIM = lunar.EX/"claims/C079.json"


def request(out, command="reproduce"):
    return lunar.experiment(Namespace(id="E074", command=command, out=out))


class Registration(TestCase):
    def test_task_and_claim(self):
        task, = (t for t in lunar.read_plan()["tasks"] if t["id"] == "E074")
        self.assertEqual((task["check"], task["depends"]), ("reproduce", ["E073"]))
        self.assertEqual(ROOT/task["evidence"], REC/"manifest.json")
        m = lunar.verify_record(REC)
        self.assertEqual((m["kind"], m["run"]["split"], m["rows"], len(m["inputs"])),
                         ("observation", "development", 1118, 38))
        claim = lunar.read_json(CLAIM)
        data = lunar.read_json(REC/"summary.json")
        self.assertEqual((claim["id"], claim["kind"], len(claim["checks"])), ("C079", m["kind"], 18))
        for item in claim["checks"]:
            self.assertEqual(item["run"], "E074")
            value = data
            for key in item["path"]:
                value = value[key]
            self.assertIs(type(value), type(item["value"]))
            self.assertEqual(value, item["value"])
        self.assertEqual((data["screen"], data["selection_screen"]), ("fail", "fail"))
        self.assertEqual((len(data["gates"]), len(data["failed"])), (47, 23))
        self.assertEqual(set(data["failed"]), {k for k, v in data["gates"].items() if not v})
        self.assertIsNone(data["bound_m"])
        self.assertIsNone(data["cases"]["original"]["main"]["complete_mae_mm"])
        pair = data["field_vs"]["original"]["relief"]
        self.assertEqual((pair["both"], pair["added"], pair["lost"]), (416283, 154321, 0))
        self.assertAlmostEqual(pair["paired_gain_mm"] + pair["added_gain_mm"], pair["gain_mm"])

    def test_fresh_output_and_byte_identity(self):
        local = ROOT/"local"
        local.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=local) as td:
            out = Path(td)/"copy"
            self.assertEqual(request(out), 0)
            expected = lunar.read_json(REC/"manifest.json")["outputs"]
            self.assertEqual({p.name: lunar.digest(p) for p in out.iterdir()}, expected)
            with self.assertRaisesRegex(ValueError, "fresh directory"):
                request(out)

    def test_forbidden_targets_and_commands(self):
        with patch.object(lunar.subprocess, "run") as process:
            for path in ("local", "local/../records", "tools/new", "local/worktrees/new",
                         "local/observations/new", "local/external/new", "local/thesis/new",
                         "local/05_私人记录/new", "local/a/../../tools/new"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "fresh directory"):
                    request(path)
            for command, out in (("run", "local/new"), ("reproduce", None)):
                with self.assertRaisesRegex(ValueError, "use reproduce"):
                    request(out, command)
            process.assert_not_called()

    def test_changed_files_before_dispatch(self):
        # Change the byte stream only for the named file, leaving every on-disk record intact.
        original = Path.read_bytes
        for bad in (REC/"manifest.json", CLAIM, REC/"predictions.json", REC/"summary.json",
                    REC/"trials.csv", ROOT/"05_算法代码/ellipsoid_gs/archive74.py",
                    lunar.EX/"protocols/E074.json", lunar.EX/"reviews/R365/score365.py"):
            def modified(path):
                raw = original(path)
                if path != bad:
                    return raw
                if path == CLAIM:
                    return raw.replace(b'"fail"', b'"nominal_only"')
                if path.name == "manifest.json":
                    data = json.loads(raw)
                    del data["inputs"]["05_算法代码/ellipsoid_gs/archive74.py"]
                    return json.dumps(data).encode()
                return raw + b" "
            with self.subTest(file=bad.name), patch.object(Path, "read_bytes", modified), \
                    patch.object(lunar.subprocess, "run") as process:
                with self.assertRaisesRegex(ValueError, "E074: .*changed"):
                    request("local/should-not-run")
                process.assert_not_called()

    def test_missing_claim(self):
        original = Path.is_file
        with patch.object(Path, "is_file", lambda p: p != CLAIM and original(p)):
            with self.assertRaisesRegex(ValueError, "C079"):
                lunar.verify_record(REC)

    def test_changed_replay_bytes(self):
        # Same decoded values but different bytes must also fail on the output side.
        local = ROOT/"local"
        local.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=local) as td:
            for name in ("summary.json", "trials.csv"):
                target = Path(td)/name
                def fake_run(*args, **kwargs):
                    target.mkdir()
                    for file in ("summary.json", "trials.csv"):
                        data = (REC/file).read_bytes()
                        (target/file).write_bytes(data + (b"\n" if file == name else b""))
                with self.subTest(file=name), patch.object(lunar.subprocess, "run", fake_run):
                    with self.assertRaisesRegex(ValueError, "replay mismatch in "+name):
                        request(target)


if __name__ == "__main__":
    main()
