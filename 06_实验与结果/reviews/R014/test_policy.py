"""Counterexamples. Only public tables and in-memory synthetic events."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import audit
from sequence import SCOPE, KEYS, PLAN, LABELS, cache_key, commitment, digest, state


class Existing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = audit.sources(ROOT)
        cls.gate, cls.report = audit.build(cls.d)
        cls.cases = tuple(cls.gate.cases.values())
        cls.pass_key = cls.gate.cases["south_lola_5729_94001_2"]
        cls.old = cls.gate.cases["south_lola_10942_93466_4"]

    def test_public_digest(self):
        with patch("audit.subprocess.check_output", return_value=b"wrong metadata"):
            with self.assertRaises(ValueError):
                audit.sources()

    def test_all_cases_exact_order(self):
        self.assertEqual(634, len(self.cases))
        self.assertTrue(self.gate.allows(self.cases, "archive_geometry", complete=True))
        self.assertFalse(self.gate.allows(self.cases[1:], "archive_geometry", complete=True))
        self.assertFalse(self.gate.allows(self.cases[::-1], "inventory"))
        self.assertFalse(self.gate.allows(self.cases[:2]*2, "inventory"))
        self.assertFalse(self.gate.allows([], "inventory"))

    def test_forgeries(self):
        x = self.old
        for field, val in (("identity", x.identity.replace("V1.04", "V1.05")),
                           ("identity", x.identity.replace("LRO-LOLA", "SELENE-LALT")),
                           ("identity", x.identity.replace("113090838", "changed")),
                           ("identity", self.pass_key.identity), ("group", "fit"),
                           ("case", self.pass_key.case), ("camera", "LC"),
                           ("exposure", "conditional_prior_visibility"), ("status", "rejected"),
                           ("geometry", "unverified"), ("prior", 1)):
            with self.subTest(field=field, value=val):
                self.assertFalse(self.gate.allows([self.pass_key, replace(x, **{field: val})], "inventory"))
        for obj in ([x.camera, 1., 2., 20., 0.], None, self.pass_key.case, {"case": x.case}):
            self.assertFalse(self.gate.allows([obj], "archive_geometry"))

    def test_rejections_never_develop(self):
        bad = [k for k in self.cases if k.status != "ok"]
        self.assertEqual(138, len(bad))
        for entry in self.cases:
            for op in ("read_image", "read_height", "fit_candidate_count", "debug_candidate_count",
                       "train", "register", "calibrate", "score", "cache", "export", "predict", "unknown"):
                self.assertFalse(self.gate.allows([entry], op))
        self.assertFalse(self.gate.allows([self.pass_key], "inventory", task="E007"))

    def test_spot_frame_and_orbit_are_distinct(self):
        for orbit, frame, good in ((5729, 94001, [2, 3]), (10942, 93466, [4])):
            batch = [self.gate.cases[f"south_lola_{orbit}_{frame}_{s}"] for s in range(1, 6)]
            self.assertEqual(good, [i for i, e in enumerate(batch, 1) if e.status == "ok"])
            self.assertEqual(1, len({e.exposure for e in batch}))
            self.assertFalse(self.gate.allows(batch, "train"))
        t = self.report["locked"][10942]
        self.assertEqual([13, 3], t["legacy_points_frames"])
        self.assertEqual((0, 0), (t["legacy_shared_points"], t["legacy_shared_frames"]))
        self.assertEqual(255, sum(e.exposure == "legacy_whole_orbit" for e in self.cases))
        self.assertEqual(246, sum(e.exposure == "legacy_whole_orbit" and e.status == "ok" for e in self.cases))
        self.assertEqual([0, 0], self.report["locked"][3469]["input_points_frames"])
        self.assertEqual([0, 0], self.report["locked"][5555]["input_points_frames"])

    def test_cross_links_do_not_add(self):
        t = self.report["locked"][10942]
        self.assertEqual((14, 13, 12), (t["old_comparisons_to_A"], t["legacy_points_frames"][0],
                                        t["old_A_and_stereo"]))
        self.assertEqual(0, t["old_coverage_and_current"])
        self.assertEqual(8275, self.report["by_group"]["locked_outside"])

    def test_outside_and_excluded(self):
        examples = {e.group: e for _, e in self.gate.by_id.values()}
        for role in ("nac_excluded", "locked_outside", "outside", "fit", "debug"):
            item = examples[role]
            self.assertEqual(role == "fit", self.gate.allows([item], "fit_candidate_count"))
            self.assertEqual(role == "debug", self.gate.allows([item], "debug_candidate_count"))
            self.assertFalse(self.gate.allows([item], "archive_geometry"))
            self.assertFalse(self.gate.allows([item], "train"))
        self.assertFalse(self.gate.allows([examples["fit"], self.pass_key], "fit_candidate_count"))

    def test_auxiliary_contamination(self):
        op = "archive_geometry"
        safe = ("public_index", "fixed_geometry", "frozen_fit_row_offset")
        self.assertTrue(self.gate.allows([self.pass_key], op, inputs=safe))
        for hazard in ("old_A_mask", "ortho", "current_residual", "full_scene_normalization",
                       "native_pixels", "SLDEM", "legacy_alignment", "LALT_range", "shared_cache",
                       "test_fitted_shift", "new_track", "implicit_prior", "raw_height"):
            self.assertFalse(self.gate.allows([self.pass_key], op, inputs=safe+(hazard,)))

    def test_registration_change(self):
        d = self.d
        pid = "M150368601LC"
        with patch.dict(d["correction.json"]["observed_minus_predicted_line_px"], {pid: 0}):
            with self.assertRaises(ValueError):
                audit.fit_offset(d)
        for name in ("v1_windows.csv", "windows.csv"):
            win = next(r for r in d[name] if r["id"] == "L03")
            with patch.dict(win, {"box": "[23.39,23.41,0.65,0.66]"}):
                with self.assertRaises(ValueError):
                    audit.fit_offset(d)

    def test_tampered_source_masks(self):
        d = self.d
        with patch.dict(d["exposure_ranges.csv"][0], {"role_keys": "32"}):
            with self.assertRaises(ValueError):
                audit.roles(d)
        with patch.dict(d["trials.csv"][-1], {"exposed": "0"}):
            with self.assertRaises(ValueError):
                audit.build(d)

    def test_join_dates_and_rows_not_rank(self):
        self.assertEqual(0, self.report["e007_public_metadata"]["actual_order_mismatches"])
        self.assertEqual(101, self.report["e007_public_metadata"]["mismatches_if_one_side_sorted"])
        table = self.d["track_windows.csv"]
        for field, value in (("row", table[1]["row"]), ("date", "20080326"), ("utc", "wrong")):
            with patch.dict(table[0], {field: value}):
                with self.assertRaises(ValueError):
                    audit.site_index(self.d)

    def test_window_does_not_replace_denominator(self):
        d = self.d
        self.assertEqual((154, 42), tuple(self.report["e007_public_metadata"][x]
                         for x in ("retained_denominator", "diagnostic_window")))
        with patch.dict(d["passages.csv"][0], {"selected": "15"}):
            with self.assertRaises(ValueError):
                audit.site_index(d)


class Synthetic(unittest.TestCase):
    def setUp(self):
        rows = [(cache_key(k), "ok", digest(k)) for k in KEYS]
        rows[1] = (cache_key(KEYS[1]), "failed", "invalid_support")
        self.seal = commitment(rows)
        self.outputs = [(i, SCOPE, "output", x) for i, x in enumerate(rows)]
        self.pending = self.outputs+[(4, SCOPE, "seal", self.seal), (5, SCOPE, "witness", self.seal)]
        self.claim = (19, SCOPE, "claim", (self.seal, LABELS))
        self.finish = (21, SCOPE, "report", digest((SCOPE, self.seal, LABELS, 19)))

    def test_delay_and_terminal(self):
        self.assertEqual("waiting", state(self.pending))
        self.assertEqual("claimed", state(self.pending+[self.claim]))
        self.assertEqual("reported", state(self.pending+[self.claim, self.finish]))
        self.assertEqual("closed_missing", state(self.pending+[(21, SCOPE, "close_missing", None)]))

    def test_missing_fields_order_and_early_labels(self):
        for events in (self.outputs[:1]+self.pending[2:], self.outputs+[self.claim],
                       self.pending[:-1]+[self.claim], self.pending+[(8, SCOPE, "peek", LABELS)],
                       self.pending+[(8, SCOPE, "claim", (self.seal, LABELS[:1]))],
                       self.pending+[(8, SCOPE, "claim", (self.seal, LABELS[::-1]))],
                       self.pending+[(8, SCOPE, "claim", ("new prediction", LABELS))],
                       self.outputs+[(4, SCOPE, "seal", "different")],
                       self.pending+[(8, SCOPE, "output", self.outputs[0][-1])],
                       self.pending+[(21, SCOPE, "claim", (self.seal, LABELS))]):
            with self.assertRaises(ValueError):
                state(events)

    def test_cross_task_cache(self):
        original = cache_key(KEYS[0])
        for i, value in enumerate(("E005", "other site", "fit", "score", PLAN+"x", "new pair", KEYS[2])):
            key = original[:i]+(value,)+original[i+1:]
            with self.assertRaises(ValueError):
                state([(0, SCOPE, "output", (key, "ok", digest(KEYS[0])))])

    def test_duplicate_or_crash(self):
        claimed = self.pending+[self.claim]
        for events in (claimed+[(20, *self.claim[1:])], claimed+[(20, "renamed", *self.claim[2:])],
                       claimed+[self.finish, (22, *self.finish[1:])],
                       claimed+[(20, SCOPE, "report", "wrong claim")],
                       claimed+[(20, SCOPE, "reset", None)],
                       self.pending+[(21, SCOPE, "close_missing", None), (22, *self.claim[1:])]):
            with self.assertRaises(ValueError):
                state(events)


ROOT = None
if __name__ == "__main__":
    import sys
    from pathlib import Path
    if len(sys.argv) > 2 and sys.argv[1] == "--root":
        ROOT = Path(sys.argv[2])
        del sys.argv[1:3]
    unittest.main(verbosity=2)
