"""E020 tests adapted from next_images. No network, external cache, or science data required."""
from contextlib import nullcontext
import copy
import hashlib
import json
import io
import unittest
from unittest.mock import Mock, patch

import acquire as a
import sealed as s
import eligibility as e


def response(status=206, content_range="bytes 4-7/10", body=(b"ABCD",)):
    m = Mock(status_code=status, headers={"Content-Range": content_range})
    m.iter_content.return_value = iter(body)
    return m


class MemorySink:
    def __init__(self):
        self.data = io.BytesIO()

    def tell(self):
        return self.data.tell()

    def write(self, block):
        return self.data.write(block)

    def flush(self):
        pass

    def fileno(self):
        return 100


def fixture(pid):
    start, stop, preroll = s.TIMING[pid]
    utc = start[:-6]+"39.999" if pid == s.PIDS[0] else start[:-6]+"51.300"
    sec = int(preroll.split(":")[0][2:])
    origin = "nacr0000000"+str(s.PIDS.index(pid))
    xml = f"""<P>
    <logical_identifier>urn:nasa:pds:lro-l-lroc-3-cdr:lrolrc_1012_data:nac.{pid.lower()}</logical_identifier>
    <Identification_Area><version_id>2.0</version_id></Identification_Area>
    <file_name>{pid}.IMG</file_name><processing_level>Calibrated</processing_level>
    <frame_id>RIGHT</frame_id><orbit_number>{s.ORBITS[pid]}</orbit_number>
    <product_version_id>v1.9</product_version_id><data_quality_id>0</data_quality_id>
    <crosstrack_summing>1</crosstrack_summing><data_type>SignedLSB2</data_type>
    <axis_index_order>Last Index Fastest</axis_index_order>
    <Header><offset>0</offset><object_length>5064</object_length>
    <parsing_standard_id>PDS3</parsing_standard_id></Header>
    <Array_2D_Image><offset>5064</offset></Array_2D_Image>
    <Axis_Array><axis_name>Line</axis_name><elements>52224</elements></Axis_Array>
    <Axis_Array><axis_name>Sample</axis_name><elements>5064</elements></Axis_Array>
    <file_size unit="byte">528929736</file_size>
    <md5_checksum>{hashlib.md5(pid.encode(), usedforsecurity=False).hexdigest()}</md5_checksum>
    <preroll_time>{utc}Z</preroll_time><start_date_time>{start}Z</start_date_time>
    <stop_date_time>{stop}Z</stop_date_time>
    <spacecraft_clock_preroll_count>{preroll}</spacecraft_clock_preroll_count>
    <spacecraft_clock_start_count>1/{sec}:50000</spacecraft_clock_start_count>
    <spacecraft_clock_stop_count>1/{sec+22}:60000</spacecraft_clock_stop_count>
    <line_code>1</line_code><line_exposure_code>2</line_exposure_code>
    <line_exposure_duration unit="ms">0.42293333333333333</line_exposure_duration></P>"""
    head = f"""PDS_VERSION_ID = PDS3
PRODUCT_ID = {pid}
RECORD_TYPE = FIXED_LENGTH
RECORD_BYTES = 5064
LABEL_RECORDS = 1
^IMAGE = 2
DATA_SET_ID = LRO-L-LROC-3-CDR-V1.0
PRODUCT_TYPE = CDR
PRODUCT_VERSION_ID = v1.9
INSTRUMENT_ID = LROC
FRAME_ID = RIGHT
ORBIT_NUMBER = {s.ORBITS[pid]}
LINE_SAMPLES = 5064
SAMPLE_BITS = 16
SAMPLE_TYPE = LSB_INTEGER
CROSSTRACK_SUMMING = 1
DATA_QUALITY_ID = 0
LINES = 52224
FILE_RECORDS = 104449
LRO:SPACECRAFT_CLOCK_PREROLL_COUNT = {preroll}
SPACECRAFT_CLOCK_START_COUNT = 1/{sec}:50000
SPACECRAFT_CLOCK_STOP_COUNT = 1/{sec+22}:60000
LRO:LINE_EXPOSURE_CODE = 2
LRO:LINE_CODE = 1
LINE_EXPOSURE_DURATION = 0.422933 <ms>
LRO:PREROLL_TIME = {utc}
START_TIME = {start}
STOP_TIME = {stop}
ORIGINAL_PRODUCT_ID = {origin}
END"""
    return xml.encode(), head.encode().ljust(5064)


class Tests(unittest.TestCase):
    def test_cross_day_pair(self):
        a0, b0 = items = [s.labels(pid, *fixture(pid)) for pid in s.PIDS]
        s.pair(items, attached=True)
        for field in ("original_id", "lidvid", "label_sha256", "archive_md5", "orbit", "header_sha256"):
            b = copy.deepcopy(b0)
            b[field] = a0[field]
            self.assertRaises(ValueError, s.pair, [a0, b], True)
        self.assertRaises(ValueError, s.pair, items[::-1])
        b = copy.deepcopy(b0)
        b["timing"]["preroll_time"] = a0["timing"]["stop_date_time"]
        self.assertRaises(ValueError, s.pair, [a0, b])
        self.assertIn("/2012213/", a0["url"])
        self.assertIn("/2012214/", b0["url"])

    def test_mismatch(self):
        pid = s.PIDS[0]
        x, h = fixture(pid)
        for before, after in ((b"RIGHT", b"LEFT"), (b"14225", b"14227"), (b"v1.9", b"v1.8"),
                              (b"2012-07-31", b"2012-08-01"), (b"52224", b"52223"),
                              (b"0.422933", b"0.422932"), (b"365462080", b"365462081")):
            self.assertRaises(ValueError, s.labels, pid, x.replace(before, after), h)
            self.assertRaises(ValueError, s.labels, pid, x, h.replace(before, after))
        self.assertRaises(ValueError, s.labels, pid, x, h[:-1])
        self.assertRaises(ValueError, s.xml_info, pid, x.replace(b"<P>", b"<!DOCTYPE P><P>"))
        self.assertRaises(ValueError, s.clock, "1/222:65536")

    def test_unfinished_reservation(self):
        ledger = Mock()
        ledger.exists.return_value = True
        log = dict(event="reserve", request=1, wanted=200, charge=65736, total=65736,
                   pid=s.PIDS[0], ext=".xml", start=None)
        ledger.read_bytes.return_value = (json.dumps(log)+"\n").encode()
        with patch.object(a, "cache", return_value=ledger):
            self.assertRaisesRegex(ValueError, "interrupted reservation", a.Ledger)

    def test_gate(self):
        with patch.object(a, "gate", return_value={}), patch.object(a, "committed", return_value=b"changed"), \
                patch.object(a, "exclusive") as local, patch.object(a.requests, "Session") as network:
            with self.assertRaisesRegex(ValueError, "gate changed"):
                a.acquire()
            local.assert_not_called()
            network.assert_not_called()

    def test_names(self):
        for bad in (s.PIDS[0][:-2]+"LC", "test", "../"+s.PIDS[1]):
            self.assertRaises(ValueError, s.archive, bad, ".IMG")
            self.assertRaises(ValueError, s.cache, bad+".IMG")
        self.assertRaises(ValueError, s.archive, s.PIDS[1], ".JPG")

    def test_xml_decimal_precision(self):
        self.assertTrue(a.exposure_matches("0.42293333333333333", "0.422933"))
        self.assertFalse(a.exposure_matches("0.42293333333333332", "0.422933"))
        self.assertFalse(a.exposure_matches("0.42293333333333333", "0.422934"))
        self.assertFalse(a.exposure_matches("0.42293333333333333", "0.422933", "0.000422933"))
        self.assertFalse(a.exposure_matches("0.422933", "0.422933"))

    def test_budget(self):
        cost = a.RESERVE+a.BLOCK
        self.assertEqual(a.plan_charge(a.LIMIT-cost, a.BLOCK), cost)
        self.assertRaises(ValueError, a.plan_charge, a.LIMIT-cost+1, a.BLOCK)
        self.assertRaises(ValueError, a.plan_charge, 0, 0)
        self.assertGreaterEqual(a.WAIT, 1.5)

    def test_reject_before_body(self):
        for bad in (response(200), response(302), response(206, "bytes 5-8/10"), response(206, "bytes 4-7/11")):
            self.assertRaises(ValueError, a.receive, bad, io.BytesIO(), 4, 4, 10)
            bad.iter_content.assert_not_called()

    def test_guard_size(self):
        out = io.BytesIO()
        self.assertRaises(ValueError, a.receive, response(body=[b"ABCDE"]), out, 4, 4, 10)
        self.assertEqual(out.tell(), 0)
        self.assertRaises(a.Transient, a.receive, response(body=[b"AB"]), out, 4, 4, 10)

    def test_resume(self):
        session = Mock()
        session.get.side_effect = [nullcontext(response(body=[b"AB"])),
                                   nullcontext(response(206, "bytes 6-7/10", [b"CD"]))]
        book, out = Mock(), MemorySink()
        with patch.object(a.time, "sleep") as sleep, patch.object(a.os, "fsync"):
            a.request(session, book, s.PIDS[0], out, 4, 8, 10)
        self.assertEqual(out.data.getvalue(), b"ABCD")
        self.assertEqual([x.kwargs["headers"]["Range"] for x in session.get.call_args_list], ["bytes=4-7", "bytes=6-7"])
        self.assertEqual([c.args[-1] for c in book.reserve.call_args_list], [4, 2])
        self.assertEqual([c.args[0] for c in book.add.call_args_list], ["failure", "received"])
        self.assertTrue(all(c.args[0] >= 1.5 for c in sleep.call_args_list))

    def test_label_boundary(self):
        raw = ("PDS_VERSION_ID = PDS3\nPRODUCT_ID = "+s.PIDS[0]+
               "\nRECORD_TYPE = FIXED_LENGTH\nRECORD_BYTES = 5064\nLABEL_RECORDS = 1\n^IMAGE = 2\n").encode()
        head = raw.ljust(2048)
        s.prefix(s.PIDS[0], head)
        self.assertRaises(ValueError, s.prefix, s.PIDS[1], head)
        self.assertRaises(ValueError, s.prefix, s.PIDS[0], head.replace(b"= 2", b"= 1"))

    def test_whole_archive(self):
        label = b"synthetic header".ljust(s.HEADER)
        raw = label+b"dummy archive bytes"
        info = dict(bytes=len(raw), header_sha256=s.sha(label),
                    archive_md5=hashlib.md5(raw, usedforsecurity=False).hexdigest())
        self.assertEqual(s.hashes(io.BytesIO(raw), info, label), s.sha(raw))
        for bad in (raw[:-1], raw[:-1]+b"?", b"?"+raw[1:]):
            self.assertRaises(ValueError, s.hashes, io.BytesIO(bad), info, label)

    def test_spacing_and_identity(self):
        self.assertTrue(e.inside(e.CENTER))
        self.assertFalse(e.inside([e.CENTER[0], e.CENTER[1]+4]))
        one = dict(window="1168-1-1", orbit=1168, first_seq=1, frames=1, lon_e=e.CENTER[0], lat_n=e.CENTER[1])
        self.assertRaisesRegex(ValueError, "window identity", e.geometry, [one, one], [], [], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
