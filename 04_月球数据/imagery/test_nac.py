"""离线测试。不下载资料，不改统计文件；完整检查需 --all 下载。"""
import csv
import hashlib
import importlib.util
import unittest
import warnings
from pathlib import Path

import numpy as np

from fetch_nac import DATA, IDS
from nac import FIRST, HEIGHT, label, map_image, read_strip, read_window, strip_path, to_iof

OUT = Path(__file__).resolve().parent


class NACTest(unittest.TestCase):
    def test_special_codes(self):
        meta = {"VALID_MINIMUM": "-32752", "SCALING_FACTOR": "3.05185094759972e-05"}
        dn = np.array([-32768, -32767, -32766, -32765, -32764, -32753,
                       -32752, -1, 0, 1, 32767], dtype="<i2")
        values = to_iof(dn, meta)
        self.assertTrue(np.all(np.isnan(values[:6])))
        np.testing.assert_allclose(values[6:], dn[6:] / 32767, rtol=1e-6)

    def test_strips(self):
        with (OUT / "strips.csv").open(encoding="utf-8") as stream:
            rows = {r["product"]: r for r in csv.DictReader(stream)}
        self.assertEqual(set(rows), set(IDS))
        for pid in IDS:
            with self.subTest(pid=pid):
                row = rows[pid]
                raw = strip_path(pid).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])
                iof, first = read_strip(pid)
                self.assertEqual(first, int(row["first_line"]))
                self.assertEqual(iof.shape, (HEIGHT, 5064))
                valid = np.isfinite(iof)
                self.assertEqual(int(valid.sum()), int(row["valid"]))
                start = 24 if pid.endswith("RC") else 40
                self.assertTrue(np.all(valid[:, start:start+5000]))
                self.assertFalse(np.any(valid[:, :start]) or np.any(valid[:, start+5000:]))

    def test_tracks_inside_strips(self):
        images = {pid: read_strip(pid) for pid in IDS}
        for name in ("tie_points.csv", "joint_tracks.csv"):
            with (OUT / name).open(encoding="utf-8") as stream:
                points = list(csv.DictReader(stream))
            self.assertGreater(len(points), 0)
            for item in points:
                if name == "tie_points.csv":
                    views = [(item["view"+i], item["sample"+i], item["line"+i]) for i in "12"]
                else:
                    views = [(pid, item[pid+"_sample"], item[pid+"_line"]) for pid in IDS
                             if pid+"_sample" in item]
                    self.assertEqual(len(views), 4)
                for pid, x, y in views:
                    a, start = images[pid]
                    column, line = round(float(x)), round(float(y)) - start
                    self.assertTrue(0 <= line < HEIGHT and 0 <= column < 5064)
                    self.assertTrue(np.isfinite(a[line, column]))

    @unittest.skipUnless(all((DATA / (p+".IMG")).exists() for p in IDS), "8 full CDRs required")
    def test_full_images(self):
        for pid in IDS:
            with self.subTest(pid=pid):
                path = DATA / f"{pid}.IMG"
                iof, start = read_strip(pid)
                sampled, valid = read_window(path, start, 0, HEIGHT, 5064)
                np.testing.assert_equal(sampled, iof)
                np.testing.assert_equal(valid, np.isfinite(iof))
                for args in [(-1, 0, 1, 1), (0, -1, 1, 1), (52223, 5063, 2, 1),
                             (0, 5063, 1, 2), (0, 0, 1, 0)]:
                    with self.assertRaises(ValueError):
                        read_window(path, *args)

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "GDAL cross-check requires rasterio")
    @unittest.skipUnless(any((DATA / (p+".IMG")).exists() for p in IDS), "full CDR required")
    def test_gdal(self):
        import rasterio
        for pid in IDS:
            path = DATA / f"{pid}.IMG"
            if not path.exists():
                continue
            with self.subTest(pid=pid), warnings.catch_warnings():
                warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
                image, meta = map_image(path)
                self.assertEqual(meta, label(DATA / f"{pid}.lbl"))
                with rasterio.open(path) as ds:
                    self.assertEqual(ds.driver, "PDS")
                    self.assertEqual(ds.shape, image.shape)
                    self.assertAlmostEqual(ds.scales[0], float(meta["SCALING_FACTOR"]), places=14)
                    self.assertEqual(ds.nodata, -32768)
                    self.assertFalse(ds.crs)
                    self.assertIsNone(ds.rpcs)
                    for row in [0, FIRST[pid[:-2]], 52223]:
                        actual = ds.read(1, window=((row, row+1), (0, 5064)))
                        np.testing.assert_array_equal(actual, image[row:row+1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
