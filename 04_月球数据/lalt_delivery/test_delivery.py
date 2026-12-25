"""Synthetic, full-length byte fixtures only. No product files or fixture I/O."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from hashlib import sha256
import inspect
from io import StringIO
import json
from types import MappingProxyType
import unittest
from unittest.mock import patch

from lalt_flags import DAYS
from . import SourceError, flags
from . import _adapter


ORDER = ("20080312", "20080629", "20080326")
LO = b" NON NML  LO"
HI = b"NON NML HI  "


def _ti(value):
    return f"{value:10d}".encode("ascii")


def _table(count, offset, is_rd):
    # Fill every unused byte with non-ASCII sentinels, including data row ends.
    # The delivery layer is not allowed to interpret any of them.
    header = b"#TI  SYNTHETIC COLUMN NAMES".ljust(160) + b"\r\n"
    raw = bytearray(header + b"\xff"*(count*162))
    for row in range(1, count+1):
        a = row*162
        raw[a:a+10] = _ti(100+2*(row-offset))
        if is_rd:
            raw[a+55:a+67] = LO
    return bytes(raw)


def _edit(tables, day, edits):
    raw = bytearray(tables[day])
    for row, col, data in edits:
        a = row*162+col
        raw[a:a+len(data)] = data
    return {**tables, day: bytes(raw)}


def _pins(rd, labels):
    # Test-only stand-ins for the two digest values. Counts, addresses, products,
    # day order, and actual validation logic are not replaced.
    return MappingProxyType({
        day: replace(spec, received_sha256=sha256(rd[day]).hexdigest(),
                     label_sha256=sha256(labels[day]).hexdigest())
        for day, spec in DAYS.items()
    })


class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts = {d: _table(s.ts_rows, 0, False) for d, s in DAYS.items()}
        cls.rd = {d: _table(s.rd_rows, s.rd_rows-s.ts_rows, True) for d, s in DAYS.items()}
        cls.labels = {d: ("synthetic label "+d).encode().ljust(7079) for d in DAYS}
        cls.mock = _pins(cls.rd, cls.labels)

    def synthetic(self, *, ts=None, rd=None, labels=None, pins=None):
        with patch.object(_adapter, "DAYS", self.mock if pins is None else pins):
            return flags(self.ts if ts is None else ts, self.rd if rd is None else rd,
                         self.labels if labels is None else labels)

    def test_public_api_has_no_override(self):
        self.assertEqual(tuple(inspect.signature(flags).parameters), ("ts_tables", "rd_tables", "rd_labels"))
        with self.assertRaisesRegex(SourceError, "rd_label"):
            flags(self.ts, self.rd, self.labels)
        with self.assertRaises(TypeError):
            flags(self.ts, self.rd, self.labels, pins=self.mock)
        self.assertIs(_adapter.DAYS, DAYS)

    def test_nominal_schema_and_order(self):
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            pulses, pairs = self.synthetic()
        self.assertEqual(output.getvalue(), "")
        expected = [(day, r) for day in ORDER for r in range(DAYS[day].first, DAYS[day].last+1)]
        self.assertEqual([(p["day"], p["row"]) for p in pulses], expected)
        self.assertEqual([(p["day"], p["row"], p["next_row"]) for p in pairs],
                         [(d, r, r+1) for d, r in expected if r < DAYS[d].last])
        self.assertEqual((len(pulses), len(pairs)), (154, 151))
        for p in pulses:
            spec = DAYS[p["day"]]
            self.assertEqual(set(p), {"day", "row", "ti", "rd_row", "pps", "start_mode", "threshold", "notices"})
            self.assertEqual(p["rd_row"], p["row"]+spec.rd_rows-spec.ts_rows)
            self.assertEqual(p["ti"], 100+2*p["row"])
            self.assertEqual((p["pps"], p["start_mode"], p["threshold"], p["notices"]), ("NON", "NML", "LO", []))
        self.assertTrue(all(set(p) == {"day", "row", "next_row", "status_ok", "notices"}
                            and p["status_ok"] is True and not p["notices"] for p in pairs))
        self.assertEqual(json.loads(json.dumps([pulses, pairs], allow_nan=False)), [pulses, pairs])

    def test_sources_before_projection(self):
        day = ORDER[2]
        bad = _edit(self.rd, day, [(DAYS[day].last, 100, b"X")])
        with patch.object(_adapter, "_column", side_effect=AssertionError("early parsing")):
            with self.assertRaisesRegex(SourceError, day+"_rd_sha256"):
                self.synthetic(rd=bad)
            with self.assertRaisesRegex(SourceError, day+"_rd_label"):
                self.synthetic(labels={**self.labels, day: self.labels[ORDER[0]]})
            for name, tables in (("rd", self.rd), ("ts", self.ts)):
                with self.assertRaisesRegex(SourceError, name+"_size"):
                    self.synthetic(**{name: {**tables, day: tables[day][:-1]}})

    def test_day_keys_and_types(self):
        for key, batch in (("rd", self.rd), ("ts", self.ts), ("labels", self.labels)):
            for bad in ({day: batch[day] for day in sorted(batch)}, {day: batch[day] for day in ORDER[:2]},
                        {**batch, "20080101": b""}, {**batch, ORDER[0]: bytearray(b"x")}):
                with self.assertRaises(SourceError):
                    self.synthetic(**{key: bad})

    def test_ascii_header_checks(self):
        day = ORDER[0]
        for a, data in ((50, b"\xff"), (0, b" "*160), (160, b" \n"), (20, b"2008-03-12T")):
            rd = _edit(self.rd, day, [(0, a, data)])
            with self.assertRaisesRegex(SourceError, "rd_header"):
                self.synthetic(rd=rd, pins=_pins(rd, self.labels))
        with self.assertRaisesRegex(SourceError, "ts_header"):
            self.synthetic(ts=_edit(self.ts, day, [(0, 127, b"\x00")]))

    def test_state_diagnostics_are_local_and_redacted(self):
        day = ORDER[0]
        m = DAYS[day].first+2
        rd = _edit(self.rd, day, [(m, 55, HI), (m+1, 55, HI), (m+3, 55, b" BAD"),
                                  (m+5, 59, b" ???"), (m+7, 63, b"\xffBAD")])
        pulses, pairs = self.synthetic(rd=rd, pins=_pins(rd, self.labels))
        self.assertEqual([p["status_ok"] for p in pairs[:4]], [True, False, None, None])
        self.assertEqual(pulses[0]["threshold"], "HI")
        self.assertEqual(pulses[2]["threshold"], "LO")
        self.assertEqual(pairs[1]["notices"], ["threshold_changed"])
        self.assertIsNone(pulses[3]["pps"])
        self.assertIsNone(pulses[5]["start_mode"])
        self.assertIsNone(pulses[7]["threshold"])
        self.assertEqual(pulses[7]["notices"], ["threshold_unverified"])
        self.assertNotIn("BAD", json.dumps(pulses))
        self.assertTrue(all(p["status_ok"] is True for p in pairs[8:]))
        self.assertEqual(len(pairs), 151)

    def test_equal_size_wrong_row_and_gap(self):
        day = ORDER[1]
        m = DAYS[day].first
        # A synthetic rearrangement shifts the first matching RD row left.
        # A further unobserved emission lies between it and the second hit.
        rd = _edit(self.rd, day, [(m-1, 0, _ti(100+2*m)), (m, 0, _ti(101+2*m))])
        pulses, pairs = self.synthetic(rd=rd, pins=_pins(rd, self.labels))
        self.assertEqual(pulses[53]["rd_row"], m-1)
        self.assertIsNone(pairs[52]["status_ok"])
        self.assertIn("rd_gap", pairs[52]["notices"])
        self.assertIs(pairs[53]["status_ok"], True)

    def test_missing_or_duplicate_counter(self):
        day = ORDER[0]
        m = DAYS[day].first
        rd = _edit(self.rd, day, [(m+2, 0, _ti(101+2*m)), (m+4, 0, _ti(102+2*m))])
        pulses, pairs = self.synthetic(rd=rd, pins=_pins(rd, self.labels))
        self.assertEqual(pulses[0]["notices"], ["rd_no_match"])
        self.assertEqual(pulses[1]["notices"], ["rd_duplicate_ti"])
        self.assertIsNone(pulses[1]["rd_row"])
        # Replacing the third RD count with a duplicate also removes the third hit.
        self.assertEqual(pulses[2]["notices"], ["rd_no_match"])
        self.assertTrue(all(p["status_ok"] is None for p in pairs[:3]))
        self.assertIs(pairs[3]["status_ok"], True)

    def test_uncertain_counters_do_not_interrupt_other_days(self):
        first, second, third = ORDER
        ts = _edit(self.ts, first, [(DAYS[first].first, 0, b"          ")])
        ts = _edit(ts, second, [(DAYS[second].first, 0, _ti(1))])
        pulses, pairs = self.synthetic(ts=ts)
        self.assertEqual((len(pulses), len(pairs)), (154, 151))
        self.assertIsNone(pulses[0]["ti"])
        self.assertIn("segment_1_ts_malformed_ti", pulses[0]["notices"])
        self.assertIn("segment_1_ts_unresolved_reset", pairs[52]["notices"])
        self.assertTrue(all(p["status_ok"] is None for p in pairs[:104]))
        self.assertTrue(all(p["day"] == third and p["status_ok"] is True for p in pairs[104:]))

    def test_only_ti_and_matched_states_affect_output(self):
        # Digest approval is also changed for this synthetic RD object.
        # Non-target state bytes and unused columns are opaque to delivery.
        d = ORDER[0]
        m = DAYS[d].first
        ts = _edit(self.ts, d, [(m, 10, b"\x00"*152)])
        rd = _edit(self.rd, d, [(m+2, 10, b"\x00"*45), (m+2, 67, b"\x00"*95), (1, 55, b"\xff"*12)])
        self.assertEqual(self.synthetic(), self.synthetic(ts=ts, rd=rd, pins=_pins(rd, self.labels)))
        self.assertIs(_adapter.DAYS, DAYS)
