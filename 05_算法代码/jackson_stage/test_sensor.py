"""Synthetic-only tests. No real image, geometry, kernel or prediction."""
from dataclasses import dataclass
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

import numpy as np
import sensor as s


@dataclass
class Strip:
    data: np.ndarray
    top: int
    left: int = 0


class TestSensor(unittest.TestCase):
    def setUp(self):
        self.pos = dict(lon_E=1., lat_N=2.)
        self.p = {pid: dict(inside=True, sample=123., line=line)
                  for pid, line in zip(s.PIDS, [500.5, 501.5])}
        self.cams = {pid: SimpleNamespace(span=s.SCIENCE) for pid in s.PIDS}
        self.model = SimpleNamespace(rt=SimpleNamespace(PIDS=s.PIDS, project=lambda *args: self.p), Strip=Strip)

    def test_unflipped(self):
        pair = [np.broadcast_to(np.arange(s.HEIGHT, dtype="<i2")[:, None], (s.HEIGHT, s.WIDTH)),
                np.broadcast_to(np.arange(s.WIDTH, dtype="<i2")[None], (s.HEIGHT, s.WIDTH))]
        a, b = s.native(self.cams, self.model, self.pos, pair)
        self.assertEqual((a.top, b.top), (300, 302))
        self.assertEqual(a.data.shape, (400, 5064))
        self.assertTrue(np.isnan(b.data[:, [23, 5024]]).all())
        self.assertEqual(b.data[0, 24], np.float32(24*s.SCALE))
        self.assertEqual(b.data[-1, 5023], np.float32(5023*s.SCALE))
        self.assertEqual(a.data[0, 30], np.float32(300*s.SCALE))
        self.assertEqual(a.data[-1, 30], np.float32(699*s.SCALE))
        stub = SimpleNamespace(identify=lambda x: hashlib.sha256(x.tobytes()).hexdigest(),
                               __file__=s.IMAGE_CODE/"delivery.py")
        with patch.dict(sys.modules, delivery=stub):
            info = s.describe(self.cams, self.model, self.pos, (a, b))
            self.assertEqual(info["finite"], [2000000]*2)
            self.assertEqual(info["line0"], info["actual_line0"])
            self.assertRaises(ValueError, s.describe, self.cams, self.model, self.pos, (b, a))

    def test_nulls(self):
        dn = np.zeros((1, s.WIDTH), dtype="<i2")
        dn[0, 24:28] = [-32768, -32753, -32752, 32767]
        mask = np.isfinite(s.to_if(dn))
        self.assertEqual(list(mask[0, 24:28]), [False, False, True, True])
        self.assertRaises(ValueError, s.to_if, dn.astype(">i2"))

    def test_bounds(self):
        p = self.p[s.PIDS[0]]
        for line in (199., 52025., np.nan):
            p["line"] = line
            self.assertRaises(ValueError, s.geometry, self.cams, self.model, self.pos)
        p.update(line=52024., sample=5023.5)
        self.assertRaises(ValueError, s.geometry, self.cams, self.model, self.pos)
        p.update(sample=23.5)
        self.assertEqual(s.geometry(self.cams, self.model, self.pos)["line0"][0], 51824)

    def test_header(self):
        line = """PRODUCT_ID=M1112885551RC
PRODUCT_VERSION_ID=v1.9
PRODUCT_TYPE=CDR
FRAME_ID=RIGHT
ORBIT_NUMBER=16254
CROSSTRACK_SUMMING=1
DATA_QUALITY_ID=0
RECORD_BYTES=5064
LABEL_RECORDS=1
^IMAGE=2
LINES=52224
LINE_SAMPLES=5064
SAMPLE_TYPE=LSB_INTEGER
SAMPLE_BITS=16
NULL=-32768
VALID_MINIMUM=-32752
SCALING_FACTOR=3.05185094759972e-05
END
"""
        head = line.encode().ljust(s.WIDTH)
        def check(x):
            s._header(s.PIDS[0], x, hashlib.sha256(x).hexdigest())
        check(head)
        self.assertRaises(ValueError, check, head.replace(b"16254", b"16256"))
        self.assertRaises(ValueError, check, head.replace(b"e-05", b"e-04"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
