"""Only fabricated bytes. No real archive, label cache or network access."""
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from math import degrees
import struct
import unittest
from unittest.mock import patch

from custody import HZ, TURN, Point, Span, Window, e7, frames, project, receipt, seal_plan
from pds import DE421, FORMAT, INDEX, PINS, check_range, label, locate, scan_plan

T0 = datetime(2011, 2, 4)
ORB = 77
PRODUCT = "LOLARDR_110350000"
STEP = 153391689
BASE = 130 * HZ - 12345
ANGLE = 300


def window(site="A", start=1, n=3):
    points = []
    for j in range(start, start + n):
        sec, tick = divmod(BASE + j * STEP, HZ)
        for spot in (1, 2, 5):
            points.append(Point(site, ORB, j, T0 + timedelta(seconds=50 + j / 28),
                                sec, tick, spot, TURN - spot, -j, 0, round(degrees(ANGLE / 20000), 3)))
    return Window(site, ORB, start, n, tuple(points))


def clock_bytes(total):
    sec, tick = divmod(total, HZ)
    return sec.to_bytes(4, "little", signed=True) + tick.to_bytes(4, "little")


def frame(j, poison=170):
    packet = bytearray([poison] * 256)
    packet[:8] = clock_bytes(BASE + j * STEP)
    # Independent one-based PDS field positions. Other bytes remain opaque.
    for i, offset in enumerate([41, 81, 121, 161, 201], 1):
        packet[offset-1:offset+3] = (-i).to_bytes(4, "little", signed=True)
        packet[offset+3:offset+7] = (-j).to_bytes(4, "little", signed=True)
        packet[offset+35:offset+39] = (512).to_bytes(4, "little")
    packet[240:242] = ANGLE.to_bytes(2, "little")
    return bytes(packet)


def detached():
    return f"""PDS_VERSION_ID = PDS3
DATA_SET_ID = "LRO-L-LOLA-3-RDR-V1.0"
INSTRUMENT_ID = LOLA
TARGET_NAME = MOON
PRODUCT_ID = {PRODUCT}_DAT
FILE_NAME = "{PRODUCT}.DAT"
^TABLE = "{PRODUCT}.DAT"
PRODUCT_TYPE = "RDR"
RECORD_TYPE = FIXED_LENGTH
PRODUCT_VERSION_ID = V1.04
ORBIT_NUMBER = {ORB}
COORDINATE_SYSTEM_NAME = "{DE421}"
START_TIME = {T0.isoformat()}
STOP_TIME = {(T0 + timedelta(hours=1)).isoformat()}
FILE_RECORDS = 3500
RECORD_BYTES = 256
ROW_BYTES = 256
ROWS = 3500
COLUMNS = 66
^STRUCTURE = LOLARDR.FMT
END
""".encode("ascii")


class Artificial(unittest.TestCase):
    def setUp(self):
        self.one = window()
        self.two = window("B", 5, 1)
        self.windows = (self.one, self.two)
        self.packets = [frame(j) for j in range(7)]
        self.span = Span(ORB, PRODUCT, 3500, 121, 127)

    def run_scan(self, packets=None):
        return project(BytesIO(b"".join(packets or self.packets)), self.span, self.windows)

    def test_each_byte_decoded(self):
        stream = BytesIO(b"".join(self.packets))
        calls = []
        unpack = struct.unpack

        def checked(fmt, b):
            calls.append((stream.tell() - len(b), fmt))
            return unpack(fmt, b)

        with patch("struct.unpack", side_effect=checked):
            matched = project(stream, self.span, self.windows)
        expected = []
        for i in range(7):
            expected.append((256*i, "<iI"))
            if i in (1, 2, 3, 5):
                expected.extend((256*i + n, f) for n, f in [
                    (40, "<ii"), (76, "<I"), (80, "<ii"), (116, "<I"),
                    (200, "<ii"), (236, "<I"), (240, "<H")])
        self.assertEqual(calls, expected)
        self.assertEqual(stream.tell(), 7 * 256)
        self.assertEqual([x.record for x in matched], [122]*3 + [123]*3 + [124]*3 + [126]*3)
        self.assertEqual(matched, self.run_scan([frame(i, 0) for i in range(7)]))

    def test_all_slot_sets_and_lengths(self):
        for n in (1, 2, 3):
            for k in range(2, 6):
                for slots in combinations(range(1, 6), k):
                    w = window(n=n)
                    pts = tuple(replace(p, spot=i, lon_e7=TURN-i)
                                for p in w.points if p.spot == 1 for i in slots)
                    w = replace(w, points=tuple(reversed(pts)))
                    matched = project(BytesIO(b"".join(self.packets)), self.span, (w,))
                    self.assertEqual(tuple(m.point for m in matched), pts)
                    plan = seal_plan((w,), {ORB: self.span}, matched)
                    block = b"".join(self.packets[1:1+n])
                    self.assertEqual(receipt(block, w, plan["A"], matched), sha256(block).hexdigest())

    def test_unmatched_or_malformed(self):
        with self.assertRaisesRegex(ValueError, "trailing"):
            self.run_scan(self.packets + [frame(7)])
        for i, value in [(0, frame(1)), (1, frame(0)), (1, frame(2)),
                         (6, frame(6)[:-1]), (5, frame(6))]:
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.run_scan(self.packets[:i] + [value] + self.packets[i+1:])
        for start, val in [(40, 0), (84, 0), (76, 1), (236, 1024), (240, 305),
                           (240, 700), (200, 2**31)]:
            buf = bytearray(frame(2))
            buf[start:start+4] = val.to_bytes(4, "little")
            with self.subTest(offset=start), self.assertRaises(ValueError):
                self.run_scan(self.packets[:2] + [bytes(buf)] + self.packets[3:])
        between = bytearray(frame(2))
        between[:8] = clock_bytes(BASE + 2 * STEP - 99)
        with self.assertRaisesRegex(ValueError, "nonconsecutive"):
            self.run_scan(self.packets[:2] + [between] + self.packets[2:6])

    def test_inputs(self):
        w = self.one
        for key, value in [("ordinal", 2), ("met", -1), ("tick", HZ), ("spot", 0),
                           ("spot", True), ("spot", 2), ("orbit", -1), ("site", "B"),
                           ("lon_e7", TURN), ("lat_e7", -(2**31)), ("flag", 1), ("off_deg", 2.1)]:
            bad = replace(w, points=(replace(w.points[0], **{key: value}),) + w.points[1:])
            with self.subTest(key=key), self.assertRaises(ValueError):
                frames((bad,))
        for wrong in [(w, w), (w, window("B", 2, 1)), (window(n=4),),
                      (replace(w, points=w.points[3:]),), (replace(w, count=2),)]:
            with self.assertRaises(ValueError):
                frames(wrong)
        self.assertEqual(e7("359.9999999"), TURN - 1)
        with self.assertRaises(ValueError):
            e7("0.00000001")
        with self.assertRaises(ValueError):
            e7("349.10000000000000000000000000000001")

    def test_no_cross_orbit_or_extra_spot(self):
        w = self.one
        other = replace(w, orbit=ORB+1, site="D",
                        points=tuple(replace(p, orbit=ORB+1, site="D") for p in w.points))
        stream = BytesIO(b"".join(self.packets))
        with self.assertRaises(ValueError):
            project(stream, self.span, (other,))
        self.assertEqual(stream.tell(), 0)
        matched = self.run_scan()
        with self.assertRaises(ValueError):
            seal_plan((*self.windows, other), {ORB: self.span}, matched)
        overlap = replace(w.points[0], spot=4, lon_e7=TURN-4)
        with self.assertRaises(ValueError):
            seal_plan(self.windows, {ORB: self.span},
                      (replace(matched[0], point=overlap),) + matched[1:])

    def test_total_join_and_hash(self):
        matches = self.run_scan()
        scans = {ORB: self.span}
        plan = seal_plan(self.windows, scans, matches)
        self.assertEqual(plan["A"].byte_range, (121*256, 124*256-1))
        self.assertEqual(plan["B"].byte_range, (125*256, 126*256-1))
        for broken in [matches[:-1], matches + (matches[0],), (matches[1],) + matches[1:],
                       (replace(matches[0], flag_u32=1024),) + matches[1:],
                       (replace(matches[0], record=121),) + matches[1:]]:
            with self.assertRaises(ValueError):
                seal_plan(self.windows, scans, broken)
        for w in self.windows:
            admitted = tuple(m for m in matches if m.point.site == w.site)
            block = b"".join(self.packets[w.first_ordinal:w.first_ordinal + w.count])
            digest = receipt(block, w, plan[w.site], admitted)
            self.assertEqual(digest, sha256(block).hexdigest())
            for bad in (block[:-1], block + frame(4), frame(0) + block[256:]):
                with self.assertRaises(ValueError):
                    receipt(bad, w, plan[w.site], admitted)
            with self.assertRaises(ValueError):
                receipt(block, w, plan[w.site], admitted[:-1])

    def test_pds_before_projection(self):
        row = f'X,"DATA/LOLA_RDR/LRO_NO_04/{PRODUCT}.LBL",,,,,,,,{T0.isoformat()},2011-02-04T01:00:00\n'
        index, fmt = row.encode("ascii"), b"synthetic format pin"
        pins = {url: (len(raw), sha256(raw).hexdigest()) for url, raw in [(INDEX, index), (FORMAT, fmt)]}
        with patch.dict(PINS, pins):
            catalog = locate(index, self.windows)
            self.assertEqual(catalog[ORB].name, PRODUCT)
            with self.assertRaises(ValueError):
                locate(index + b"!", self.windows)
            raw = detached()
            scans = scan_plan(self.windows, catalog, fmt, {ORB: raw})
            # Earliest UTC is 50.035714 s, so floor(28*A) is 1400, not 1401.
            self.assertEqual(scans[ORB], Span(ORB, PRODUCT, 3500, 761, 1544))
            for a, b in [(b"256", b"255"), (b"V1.04", b"V1.05"), (b"DE421", b"DE440"),
                         (b"77", b"78"), (b"ROWS = 3500", b"ROWS = 3501")]:
                with self.assertRaises(ValueError):
                    label(raw.replace(a, b), catalog[ORB])
            with self.assertRaises(ValueError):
                scan_plan(self.windows, catalog, fmt[:-1], {ORB: raw})
        with patch.dict(PINS, {INDEX: (2*len(index), sha256(index*2).hexdigest())}):
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                locate(index*2, self.windows)

    def test_http_contract(self):
        headers = {"Content-Length": "1792", "Content-Range": "bytes 30720-32511/896000"}
        check_range(206, headers, self.span)
        for status, change in [(200, {}), (206, {"Content-Encoding": "gzip"}),
                               (206, {"Content-Length": "1791"}),
                               (206, {"Content-Type": "multipart/byteranges"}),
                               (206, {"Content-Range": "bytes 30720-32511/896001"})]:
            with self.assertRaises(ValueError):
                check_range(status, headers | change, self.span)
        for first, last in [(0, 3), (1, 2201), (2, 1), (3500, 3501)]:
            with self.assertRaises(ValueError):
                Span(ORB, PRODUCT, 3500, first, last)


if __name__ == "__main__":
    unittest.main()
