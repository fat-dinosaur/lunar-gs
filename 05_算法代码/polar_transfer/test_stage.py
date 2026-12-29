"""Offline tests on metadata and mock responses only."""
import contextlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import zlib

from ranges import BASE, DATA, NAMES, TERRAINS, alias, read, take
from stage import inflate


class StageTests(unittest.TestCase):
    def test_only_selected_members(self):
        records = read(DATA / "ranges.json")
        self.assertEqual(set(records), set(TERRAINS))
        for terrain, record in records.items():
            self.assertEqual(record["version"]["url"], BASE + TERRAINS[terrain] + ".zip")
            self.assertEqual(set(record["entries"]), set(NAMES))
            for name, entry in record["entries"].items():
                self.assertEqual(alias(terrain, entry["member"]), name)
                self.assertLessEqual(entry["start"] + entry["compressed"], record["directory_offset"])

    def test_no_alternates(self):
        path = "Terrain05_MeanDistr/PosA_1500_Loff/Sun_30/CamL_123_0256.png"
        self.assertEqual(alias("T05", path), "A_30_L.png")
        for src, dst in (("PosA", "PosC"), ("1500", "4000"), ("Loff", "Lon"),
                         ("0256", "0512"), ("Sun_30", "Sun_350"), ("png", "xyz")):
            self.assertIsNone(alias("T05", path.replace(src, dst)))
        self.assertIsNone(alias("T06", path))
        self.assertIsNone(alias("T05", "Terrain05_MeanDistr/GroundTruth_ascii/PosA.xyz"))

    def test_reject_before_body(self):
        headers = {"Content-Length": "22", "Content-Range": "bytes 0-21/200000000"}
        for status in (200, 206, 302, 416):
            with self.subTest(status=status):
                response = SimpleNamespace(headers=headers, status_code=status, raw=Mock())
                session = Mock()
                session.get.return_value = contextlib.nullcontext(response)
                with self.assertRaises(ValueError):
                    take(session, "T06", 22)
                response.raw.read.assert_not_called()
                self.assertFalse(session.get.call_args.kwargs["allow_redirects"])
                self.assertTrue(session.get.call_args.kwargs["stream"])

    def test_decompression_bounds(self):
        stream = zlib.compress(b"abc", wbits=-15)
        valid = {"size": 3, "crc32": "352441c2"}
        self.assertEqual(inflate(stream, valid), b"abc")
        for data, meta in ((stream + b"a", valid), (stream[:-1], valid),
                           (stream, dict(valid, size=2)), (stream, dict(valid, crc32="00000000"))):
            with self.assertRaises(ValueError):
                inflate(data, meta)


if __name__ == "__main__":
    unittest.main()
