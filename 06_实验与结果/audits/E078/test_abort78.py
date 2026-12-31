"""Read-only E078 rejection cases. No files are added to the evidence directory."""
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools"))
import lunar

FOLDER = lunar.RECORDS/"E078"
FILE = FOLDER/"candidates.json"


class AbortOnly(TestCase):
    def setUp(self):
        self.project = lunar.read_plan()

    def test_exact_record_only(self):
        self.assertEqual(lunar.digest(FILE), lunar.E078_RECEIPT)
        self.assertEqual(len(lunar.read_json(FILE)["code"]), 16)
        with redirect_stdout(StringIO()) as report:
            scored = lunar.scored_folders(self.project)
        self.assertIn("aborted_before_anchors", report.getvalue())
        self.assertIn("training_allowed=false", report.getvalue())
        self.assertNotIn(FOLDER, scored)
        self.assertIn(lunar.RECORDS/"E077", scored)
        self.assertNotIn("E078", lunar.DEVELOPMENT)
        self.assertNotIn("E078", lunar.PUBLIC)
        with self.assertRaisesRegex(ValueError, "no scored record"):
            lunar.verify_record(FOLDER)

    def test_no_execution_or_output(self):
        with patch.object(lunar.subprocess, "run") as run:
            for command in ("run", "reproduce"):
                for out in (None, "local/unused"):
                    with self.assertRaisesRegex(ValueError, "aborted_before_anchors"):
                        lunar.experiment(Namespace(id="E078", out=out, command=command))
            run.assert_not_called()

    def test_deny_training_and_invented_zero(self):
        original = lunar.read_json
        for name, value in (("training_allowed", True), ("training_allowed", 0),
                            ("allow_after_native_check", True), ("candidate_lock_created", True),
                            ("selection", []), ("roles", {"keep": {}}),
                            ("actual_anchor_count", 0), ("actual_guard_births", 0)):
            def changed(path):
                row = original(path)
                if path == FILE:
                    row[name] = value
                return row
            # Test the semantic denial as well as the separate byte lock.
            with self.subTest(key=name), patch.object(lunar, "read_json", changed):
                with self.assertRaisesRegex(ValueError, "pre-anchor abort"):
                    lunar.verify_e078_abort(self.project)

    def test_receipt_protocol_and_all_locked_sources(self):
        original = Path.read_bytes
        for bad in (FILE, *(ROOT/name for name in lunar.read_json(FILE)["code"])):
            def changed(path):
                data = original(path)
                if path != bad:
                    return data
                if path == FILE:
                    item = json.loads(data)
                    item["training_allowed"] = True
                    return json.dumps(item).encode()
                return data + b"\n"
            with self.subTest(file=bad.name), patch.object(Path, "read_bytes", changed):
                with self.assertRaisesRegex(ValueError, "E078: missing or changed"):
                    lunar.verify_e078_abort(self.project)

    def test_extra_score_empty_or_missing_record(self):
        for name in ("manifest.json", "trials.csv", "summary.json", "predictions.json", "score.json", None):
            entries = [FILE, FOLDER/name] if name else []
            with self.subTest(extra=name), patch.object(Path, "iterdir", return_value=iter(entries)):
                with self.assertRaisesRegex(ValueError, "failure receipt"):
                    lunar.scored_folders(self.project)
        exists = Path.is_dir
        with patch.object(Path, "is_dir", lambda p: p != FOLDER and exists(p)):
            with self.assertRaisesRegex(ValueError, "failure receipt"):
                lunar.scored_folders(self.project)

    def test_not_a_scored_task_or_general_exception(self):
        task, = (t for t in self.project["tasks"] if t["id"] == "E078")
        for key, value in (("state", "verified"), ("check", "reproduce"),
                           ("id", "E079"), ("evidence", "other")):
            with patch.dict(task, {key: value}), self.assertRaisesRegex(ValueError, "blocked task"):
                lunar.verify_e078_abort(self.project)


if __name__ == "__main__":
    main(verbosity=2)
