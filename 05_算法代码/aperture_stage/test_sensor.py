"""Synthetic-only tests. No real image, geometry, kernel or prediction."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prediction_stage as stage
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

    def test_main_context(self):
        class Pair(dict):
            solution, timing, bus, head, engine = "grail", "pds3", "v02", "v07", "cspice"

        def probe(start=0, active=12, end=0, interrupt=False, **flags):
            n = start
            log = []
            cams = Pair(self.cams)
            vars(cams).update(flags)

            def count(key):
                self.assertEqual(key, "ALL")
                log.append(n)
                return n

            @contextmanager
            def pair():
                nonlocal n
                n = active
                try:
                    yield cams
                finally:
                    n = end

            rt = SimpleNamespace(PIDS=s.PIDS, pair=pair)
            with s.main_pair(rt, SimpleNamespace(ktotal=count)) as got:
                self.assertIs(got, cams)
                if interrupt:
                    raise RuntimeError("interrupted")
            self.assertEqual(log, [0, 12, 0])

        probe()
        for kw in ({"start": 1}, {"end": 1}, {"active": 11}, {"active": 13}, {"solution": "regular"},
                   {"bus": "v01"}, {"head": "v06"}, {"timing": "xml"}, {"engine": "other"}):
            self.assertRaises(ValueError, probe, **kw)
        self.assertRaises(RuntimeError, probe, interrupt=True)
        self.assertRaisesRegex(ValueError, "closed", probe, interrupt=True, end=1)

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

    @staticmethod
    def fake_head(pid):
        line = """PRODUCT_ID=M1098408548RC
PRODUCT_VERSION_ID=v1.9
PRODUCT_TYPE=CDR
FRAME_ID=RIGHT
ORBIT_NUMBER=14225
LINE_EXPOSURE_DURATION=0.422933 <ms>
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
        return (line.replace(s.PIDS[0], pid).replace("52224", str(s.HEIGHT))
                .replace("14225", "14227" if pid == s.PIDS[1] else "14225")).encode().ljust(s.WIDTH)

    def test_header(self):
        head = self.fake_head(s.PIDS[0])
        def check(x):
            s._header(s.PIDS[0], x, hashlib.sha256(x).hexdigest())
        check(head)
        self.assertRaises(ValueError, check, head.replace(b"14225", b"14227"))
        self.assertRaises(ValueError, check, head.replace(b"e-05", b"e-04"))
        self.assertRaises(ValueError, check, head.replace(b"0.422933", b"0.422934"))

    def test_admitted_memmap(self):
        # Miniature pseudo-images with four rows. No real stage invocation or material.
        with TemporaryDirectory(dir=s.HERE, prefix="fake_reader_") as tmp, patch.object(s, "HEIGHT", 4):
            root = Path(tmp).resolve()/stage.JOB
            catalog = root/"04_月球数据/eimmart_images/products.json"
            catalog.parent.mkdir(parents=True)
            rt = SimpleNamespace(PIDS=s.PIDS, __file__=root/"04_月球数据/eimmart_orbit/runtime.py")
            h = "0"*64
            rows, assets = [], {}
            for i, pid in enumerate(s.PIDS):
                path = root/"local/eimmart_images"/(pid+".IMG")
                path.parent.mkdir(parents=True, exist_ok=True)
                header = self.fake_head(pid)
                array = np.arange(4*s.WIDTH, dtype="<i2").reshape(4, s.WIDTH)+i
                payload = header+array.tobytes()
                path.write_bytes(payload)
                rows.append(dict(id=pid, bytes=len(payload), image_sha256=stage.sha(payload),
                                 label_sha256="a"*64, header_sha256=stage.sha(header)))
                assets[f"local/eimmart_images/{pid}.IMG"] = stage.sha(payload)
                assets[f"local/eimmart_orbit/{pid}.lbl"] = stage.sha(header)
                assets[f"local/eimmart_orbit/{pid}.xml"] = "a"*64
            catalog.write_text(json.dumps(rows), encoding="utf-8")
            with (patch.object(s, "ROOT", root), patch.object(stage, "ROOT", root),
                  patch.object(stage, "check_stage", return_value={"assets": assets}) as check):
                pairs = s.images(rt, h)
                check.assert_called_once_with(h, for_prediction=True)
                try:
                    for i, arr in enumerate(pairs):
                        self.assertFalse(arr.flags.writeable)
                        self.assertEqual(arr.shape, (4, s.WIDTH))
                        self.assertEqual(int(arr[2, 27]), 2*s.WIDTH+27+i)
                finally:
                    for arr in pairs:
                        arr._mmap.close()
                assets[f"local/eimmart_orbit/{s.PIDS[1]}.lbl"] = h
                with patch.object(s.np, "memmap") as mm:
                    self.assertRaises(ValueError, s.images, rt, h)
                    mm.assert_not_called()

    def test_no_root_reader(self):
        with patch.object(stage, "check_stage") as check, patch.object(s.np, "memmap") as mm:
            self.assertRaises(ValueError, s.images, None, "0"*64)
            check.assert_not_called()
            mm.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
