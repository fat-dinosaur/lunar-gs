"""Adversarial checks of public metadata only. Never open any listed local item."""
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
import lunar

FOLDER = lunar.RECORDS/"E079"
RECEIPT = FOLDER/"candidates.json"
REVIEW = lunar.EX/"reviews/R396"
SELECTION = REVIEW/"selection.json"
FAILURE = REVIEW/"failure.json"


class AuditStop(TestCase):
    def setUp(self):
        self.project = lunar.read_plan()

    def test_verified_before_exclusion(self):
        with redirect_stdout(StringIO()) as output:
            scored = lunar.scored_folders(self.project)
        lines = output.getvalue()
        self.assertIn("E078 development aborted_before_anchors", lines)
        self.assertIn("E079 development aborted_during_audit", lines)
        self.assertIn("selection_files=154, checkpoint_files=162", lines)
        self.assertIn("joint failed, failing condition unknown", lines)
        self.assertEqual(lines.count("training_allowed=false"), 2)
        self.assertIn(lunar.RECORDS/"E077", scored)
        for study in ("E078", "E079"):
            self.assertNotIn(lunar.RECORDS/study, scored)
            self.assertNotIn(study, lunar.PUBLIC)
            self.assertNotIn(study, lunar.DEVELOPMENT)
            with self.assertRaisesRegex(ValueError, "no scored record"):
                lunar.verify_record(lunar.RECORDS/study)

    def test_two_inventories(self):
        s = lunar.read_json(SELECTION)
        f = lunar.read_json(FAILURE)
        r = lunar.read_json(RECEIPT)
        self.assertEqual(r["selection"], lunar.digest(SELECTION))
        self.assertEqual(r["failure_sha256"], lunar.digest(FAILURE))
        self.assertEqual((len(s["files"]), len(f["files"]), r["checkpoint_files"]), (154, 161, 162))
        self.assertTrue(s["files"].items() < f["files"].items())
        self.assertEqual(f["files"].keys() - s["files"].keys(), {
            "selection.json", "keep/cpu.npz", "keep/counterfactual.json",
            "guard/cpu.npz", "guard/counterfactual.json", "ncc/cpu.npz", "ncc/counterfactual.json"})
        self.assertEqual(f["files"]["keep/cpu.npz"], f["files"]["ncc/cpu.npz"])
        self.assertNotEqual(s["files"]["bank/000.npz"], s["files"]["bank/001.npz"])
        self.assertEqual([r["partial_decisions"][m].get("birth", 0)
                          for m in s["config"]["methods"][1:]], [3, 0, 119, 2, 1, 3, 85])
        self.assertGreater(r["events"], s["config"]["cap"])
        self.assertLess(r["accounting"]["max_resident"], s["config"]["cap"])

    def test_no_command_dispatch_or_claim(self):
        with (patch.object(lunar.subprocess, "run") as run,
              patch.object(lunar, "config") as config,
              patch.object(lunar, "replay_development") as replay):
            for cmd in ("run", "reproduce"):
                for out in (None, "local/unused"):
                    with self.assertRaisesRegex(ValueError, "aborted_during_audit"):
                        lunar.experiment(Namespace(id="E079", command=cmd, out=out))
            run.assert_not_called()
            config.assert_not_called()
            replay.assert_not_called()
        fake = {"id": "claim", "checks": [{"run": "E079"}], "limitations": "none"}
        with (patch.object(Path, "glob", return_value=[Path("claim.json")]),
              patch.object(lunar, "read_json", return_value=fake),
              self.assertRaisesRegex(ValueError, "no scored record")):
            lunar.check_claims()

    def test_no_generic_skip_or_changed_task(self):
        task, = (t for t in self.project["tasks"] if t["id"] == "E079")
        for key, bad in (("state", "verified"), ("check", "reproduce"),
                         ("depends", ["E078"]), ("evidence", "other")):
            with patch.dict(task, {key: bad}), self.assertRaisesRegex(ValueError, "blocked task"):
                lunar.verify_e079_abort(self.project)
        self.project["tasks"].remove(task)
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "blocked task"):
            lunar.scored_folders(self.project)
        self.project["tasks"].append(task)
        ordinary, = (t for t in self.project["tasks"] if t["id"] == "E077")
        with (patch.dict(ordinary, {"state": "blocked", "check": "verify_abort"}),
              self.assertRaisesRegex(ValueError, "registration")):
            lunar.scored_folders(self.project)
        with (patch.dict(lunar.DEVELOPMENT, {"E079": "observation"}),
              self.assertRaisesRegex(ValueError, "registration")):
            lunar.scored_folders(self.project)

    def test_missing_or_extra_evidence(self):
        is_dir, iterdir, is_file = Path.is_dir, Path.iterdir, Path.is_file
        with (patch.object(Path, "is_dir", lambda p: p != FOLDER and is_dir(p)),
              redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "failure receipt")):
            lunar.scored_folders(self.project)
        for absent in (RECEIPT, SELECTION, FAILURE, REVIEW/"accept.json", REVIEW/"checkpoint.py"):
            with (self.subTest(absent=absent.name),
                  patch.object(Path, "is_file", lambda p: p != absent and is_file(p)),
                  self.assertRaisesRegex(ValueError, "E079: missing")):
                lunar.verify_e079_abort(self.project)
        for place in (FOLDER, REVIEW):
            for name in ("manifest.json", "trials.csv", "summary.json", "predictions.json", "score.json"):
                def augmented(p):
                    return iter([*iterdir(p), place/name]) if p == place else iterdir(p)
                with (self.subTest(place=place.name, extra=name), patch.object(Path, "iterdir", augmented),
                      self.assertRaisesRegex(ValueError, "extra")):
                    lunar.verify_e079_abort(self.project)

    def test_all_public_byte_locks(self):
        original = Path.read_bytes
        files = {ROOT/k for k in lunar.read_json(SELECTION)["config"]["code"]}
        self.assertEqual(len(files), 25)
        files.update((RECEIPT, REVIEW/"PRECHECK.md", *(REVIEW/k for k in lunar.R396_LOCKS)))
        self.assertEqual(len(files), 34)
        for bad in files:
            def alter(p):
                return original(p) + (b"\n" if p == bad else b"")
            with (self.subTest(file=bad.name), patch.object(Path, "read_bytes", alter),
                  self.assertRaisesRegex(ValueError, "E079: missing or changed")):
                lunar.verify_e079_abort(self.project)

    def assert_reject(self, path, mutate, reason):
        # Exercise semantic checks independently of the byte guards above.
        read = lunar.read_json

        def altered(p):
            obj = read(p)
            if p == path:
                mutate(obj)
            return obj
        with patch.object(lunar, "read_json", altered), self.assertRaisesRegex(ValueError, reason):
            lunar.verify_e079_abort(self.project)

    def test_forbidden_permissions_and_diagnoses(self):
        for path in (RECEIPT, FAILURE):
            for key, bad in (("training_allowed", True), ("training_allowed", 0),
                             ("stage", "select"), ("id", "E078")):
                with self.subTest(file=path.name, key=key, value=bad):
                    self.assert_reject(path, lambda r: r.update({key: bad}), "audit stop")
        for key, bad in (("allow_after_native_check", True), ("candidate_lock_created", 1),
                         ("roles", {"guard": {}}), ("completed_view_files", ["keep", "guard"]),
                         ("failed_arm", "ncc"), ("not_reached", [])):
            self.assert_reject(RECEIPT, lambda r: r.update({key: bad}), "audit stop")
        for key, bad in (("sparse_equal", False), ("sparse_equal", True),
                         ("max_abs_error", 0), ("max_abs_error", 1.1e-7)):
            self.assert_reject(RECEIPT, lambda r: r.update({key: bad}), "diagnostic")
        self.assert_reject(FAILURE, lambda r: r["frames"][1].reverse(), "diagnostic")
        self.assert_reject(SELECTION, lambda r: r["config"]["methods"].reverse(), "audit stop")
        self.assert_reject(SELECTION, lambda r: r.update(training_allowed=True), "audit stop")
        self.assert_reject(lunar.EX/"protocols/E079.json",
                           lambda r: r.update(roles={"evaluation": ["POLAR-11-A_30"]}), "protocol")

    def test_same_size_wrong_inventory_and_false_links(self):
        def swap(r):
            f = r["files"]
            a, b = "bank/000.npz", "bank/001.npz"
            f[a], f[b] = f[b], f[a]
        for path in (FAILURE, SELECTION):
            self.assert_reject(path, swap, "inventory")
        self.assert_reject(FAILURE, lambda r: r["files"].update(
            {"joint/cpu.npz": r["files"].pop("ncc/cpu.npz")}), "inventory")
        self.assert_reject(FAILURE, lambda r: r["files"].pop("ncc/cpu.npz"), "inventory")
        self.assert_reject(FAILURE, lambda r: r["files"].update({"selection.json": "0"*64}), "inventory")
        for path, key, bad in ((RECEIPT, "checkpoint_files", 161), (RECEIPT, "selection_files", 153),
                               (RECEIPT, "failure_sha256", "0"*64), (FAILURE, "selection", None)):
            self.assert_reject(path, lambda r: r.update({key: bad}), "inventory")

    def test_totals_and_ancestry(self):
        for key, value in (("events", 32_000_001), ("charged_seconds", 0), ("peak_bytes", 0)):
            self.assert_reject(RECEIPT, lambda r: r.update({key: value}), "counts")
        self.assert_reject(RECEIPT, lambda r: r["partial_decisions"]["guard"].pop("birth"), "counts")
        self.assert_reject(SELECTION, lambda r: r["config"].update(cap_scope="total"), "counts")
        self.assert_reject(SELECTION, lambda r: r["config"].update(photo="0"*64), "source")
        self.assert_reject(SELECTION, lambda r: r["config"]["source"].clear(), "source")
        self.assert_reject(REVIEW/"accept.json", lambda r: r["source"].pop(
            "05_算法代码/ellipsoid_gs/tile79.py"), "prerequisites")


if __name__ == "__main__":
    main(verbosity=2)
