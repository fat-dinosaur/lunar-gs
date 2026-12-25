"""No network, external cache, or science data required."""
from contextlib import nullcontext
import hashlib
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


class Tests(unittest.TestCase):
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
        self.assertTrue(a.exposure_matches("0.9008000000000002", "0.9008"))
        self.assertTrue(a.exposure_matches("0.900800", "0.9008"))
        self.assertFalse(a.exposure_matches("0.9008000000000003", "0.9008"))
        self.assertFalse(a.exposure_matches("0.900801", "0.9008"))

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
        with patch.object(a.time, "sleep") as sleep:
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
        one = dict(window="876-1-1", orbit=876, first_seq=1, frames=1, lon_e=e.CENTER[0], lat_n=e.CENTER[1])
        self.assertRaisesRegex(ValueError, "window identity", e.geometry, [one, one], [], [], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
