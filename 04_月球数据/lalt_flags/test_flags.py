"""No fixture I/O. Artificial counters and status octets only."""
from dataclasses import replace
import unittest

from . import DAYS, CounterColumn, Segment, StatusBytes, align, diagnose, label_matches


def pack(n):
    return f"{n:10d}".encode("ascii")


def make(day):
    spec = DAYS[day]
    extra = spec.rd_rows-spec.ts_rows
    seq = tuple(pack(100+2*i) for i in range(spec.ts_rows))
    shifted = tuple(pack(2*i) for i in range(extra))+seq
    return (CounterColumn("LALT_LGT_TS_"+day, seq), CounterColumn("LALT_RD_"+day, shifted),
            (Segment(1, spec.ts_rows, 1, spec.rd_rows),))


def changed(col, row, value):
    return replace(col, values=col.values[:row-1]+(value,)+col.values[row:])


LO = b" NON NML  LO"
HI = b"NON NML HI  "


def flags(alignment):
    return tuple(StatusBytes(m.day, m.rd_row, pack(m.ti), LO)
                 for m in alignment.links if m.rd_row is not None)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day = "20080312"
        cls.spec = DAYS[cls.day]
        cls.ts, cls.rd, cls.spans = make(cls.day)
        cls.j = align(cls.day, cls.ts, cls.rd, cls.spans)
        cls.states = flags(cls.j)

    def test_all_days_and_shift(self):
        count = pairs = 0
        for day, delta in zip(DAYS, (2, 0, 1), strict=True):
            d = DAYS[day]
            self.assertEqual((d.rd_rows+1)*162, d.received_bytes)
            self.assertFalse(label_matches(day, b"synthetic"))
            join = align(day, *make(day))
            self.assertTrue(all(m.rd_row == m.ts_row+delta for m in join.links))
            result = diagnose(join, flags(join)[::-1])
            self.assertTrue(all(e.status_ok is True for e in result.pairs))
            count += len(result.pulses)
            pairs += len(result.pairs)
        self.assertEqual((count, pairs), (154, 151))

    def test_equal_length_still_does_not_mean_paired(self):
        day = "20080629"
        ts, rd, spans = make(day)
        rd = replace(rd, values=(pack(1),)+rd.values[:-1])
        result = align(day, ts, rd, spans)
        self.assertTrue(all(l.rd_row == l.ts_row+1 for l in result.links))

    def test_nonconstant_offset_and_hidden_switch(self):
        # Move an extra pulse to between two requested hits. Endpoint LO/LO
        # cannot establish the state at the intervening non-target RD row.
        i = self.spec.first
        prev = int(self.ts.values[i-1])
        v = self.rd.values[1:]
        rd = replace(self.rd, values=v[:i+1]+(pack(prev+1),)+v[i+1:])
        j = align(self.day, self.ts, rd, self.spans)
        self.assertEqual([l.rd_row-l.ts_row for l in j.links[:3]], [1, 2, 2])
        p = diagnose(j, flags(j))
        self.assertIsNone(p.pairs[0].status_ok)
        self.assertIn("rd_gap", p.pairs[0].issues)
        self.assertIs(p.pairs[1].status_ok, True)

    def test_duplicate_on_either_side(self):
        where = self.spec.first
        for side in ("ts", "rd"):
            ts, rd = self.ts, self.rd
            if side == "ts":
                ts = changed(ts, where-1, ts.values[where-1])
            else:
                rd = changed(rd, where+1, rd.values[where+1])
            j = align(self.day, ts, rd, self.spans)
            self.assertEqual(j.links[0].issue, side+"_duplicate_ti")
            self.assertIsNone(j.links[0].rd_row)
            self.assertEqual(len(j.requested_rd), 52)

    def test_unmatched_and_no_nearest_neighbor(self):
        m = self.j.links[0]
        rd = changed(self.rd, m.rd_row, pack(m.ti+1))
        j = align(self.day, self.ts, rd, self.spans)
        self.assertEqual(j.links[0].issue, "rd_no_match")
        self.assertIsNone(diagnose(j, flags(j)).pairs[0].status_ok)

    def test_unverified_missing_or_wrong_day(self):
        for ts, rd, seg in ((None, self.rd, self.spans), (self.ts, None, self.spans),
                            (self.ts, self.rd, ()), (self.ts, self.rd, (replace(self.spans[0], ts_first=2),)),
                            (self.ts, replace(self.rd, product_id="LALT_RD_20080326"), self.spans),
                            (replace(self.ts, values=self.ts.values[1:]), self.rd, self.spans)):
            j = align(self.day, ts, rd, seg)
            self.assertFalse(j.requested_rd)
            p = diagnose(j, ())
            self.assertEqual(len(p.pulses), 53)
            self.assertTrue(all(t.status_ok is None for t in p.pairs))
        with self.assertRaises(ValueError):
            align("20080313", self.ts, self.rd, self.spans)

    def test_counter_reset_requires_joint_partition(self):
        d = self.spec
        k = d.first
        ts = replace(self.ts, values=self.ts.values[:k]+self.ts.values[:d.ts_rows-k])
        rd = replace(self.rd, values=self.rd.values[:k+2]+self.ts.values[:d.ts_rows-k])
        bad = align(self.day, ts, rd, self.spans)
        self.assertIn("segment_1_rd_unresolved_reset", bad.notices)
        self.assertFalse(bad.requested_rd)
        spans = (Segment(1, k, 1, k+2), Segment(k+1, d.ts_rows, k+3, d.rd_rows))
        j = align(self.day, ts, rd, spans)
        self.assertEqual(len(j.requested_rd), 53)
        self.assertEqual(j.links[1].rd_row, k+3)
        p = diagnose(j, flags(j))
        self.assertIsNone(p.pairs[0].status_ok)
        self.assertIs(p.pairs[1].status_ok, True)

    def test_bad_ti_invalidates_segment(self):
        for invalid in (b" "*10, b"   1.00000", b"\xff"*10, b"1"*11, b"    -12345", b"0"*162):
            j = align(self.day, self.ts, changed(self.rd, 1, invalid), self.spans)
            self.assertFalse(j.requested_rd)
            self.assertIn("segment_1_rd_malformed_ti", j.notices)

    def test_hi_lo_and_threshold_change(self):
        h = tuple(replace(s, codes=HI) for s in self.states[:2])+self.states[2:]
        result = diagnose(self.j, h)
        self.assertEqual([p.status_ok for p in result.pairs[:3]], [True, False, True])
        self.assertIn("threshold_changed", result.pairs[1].issues)
        self.assertEqual(result.pulses[0].codes, HI)

    def test_unknown_for_nonstandard_codes(self):
        for raw, code in ((b" ALT"+LO[4:], "pps_unverified"), (b" non"+LO[4:], "pps_unverified"),
                          (LO[:4]+b" BAD"+LO[8:], "start_unverified"),
                          (LO[:8]+b" 5.0", "threshold_unverified"),
                          (LO[:8]+b"    ", "threshold_unverified"),
                          (LO[:8]+b"\xff"*4, "threshold_unverified")):
            p = diagnose(self.j, (replace(self.states[0], codes=raw),)+self.states[1:])
            self.assertEqual(p.pulses[0].issues, (code,))
            self.assertIsNone(p.pairs[0].status_ok)
            self.assertEqual(p.pulses[0].codes, raw)

    def test_status_binding_and_excess(self):
        s = self.states[0]
        for items, code in (((), "status_missing"), ((s, s), "status_duplicate"),
                            ((replace(s, ti=pack(1001)),), "status_ti_mismatch"),
                            ((replace(s, day="20080629"),), "status_missing"),
                            ((replace(s, codes=b" "*162),), "status_width")):
            p = diagnose(self.j, items+self.states[1:])
            self.assertIn(code, p.pulses[0].issues)
            self.assertIsNone(p.pairs[0].status_ok)
            self.assertEqual(len(p.pairs), 52)
        p = diagnose(self.j, self.states+(replace(s, rd_row=1),))
        self.assertIn("unrequested_status", p.notices)

    def test_exact_bytes_and_no_other_fields(self):
        # No real source row is used. All disallowed fields contain non-ASCII sentinels.
        m = self.j.links[0]
        mock = bytearray(b"\xff"*162)
        mock[:10] = f"{m.ti:010d}".encode("ascii")
        mock[55:67] = LO
        sample = StatusBytes(m.day, m.rd_row, bytes(mock[:10]), bytes(mock[55:67]))
        p = diagnose(self.j, (sample,)+self.states[1:])
        self.assertTrue(p.pairs[0].status_ok)
        self.assertIsNone(diagnose(self.j, (replace(sample, codes=bytes(mock[54:66])),)
                                   +self.states[1:]).pairs[0].status_ok)
