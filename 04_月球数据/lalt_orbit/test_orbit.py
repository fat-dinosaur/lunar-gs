"""Offline checks. No kernels or network needed."""
import csv
import json
import unittest
from unittest.mock import patch, MagicMock

import acquire as net
import runtime as rt
import tracks as tr


class TestOrbit(unittest.TestCase):
    def test_geometry(self):
        origin = rt.world(*rt.CENTER)
        basis = rt.esu(origin)
        self.assertAlmostEqual(rt.np.linalg.det(basis), -1., places=12)
        for x, y, z in rt.np.eye(3):
            d = rt.local(x, -y, z)-origin
            self.assertLess(rt.np.linalg.norm(d@basis-[x, y, z]), 1e-6)
        self.assertEqual(rt.world(32, 45, [-11, 0, 11]).shape, (3, 3))
        for pos in ((90, -91, 0), (rt.np.nan, 0, 0), (0, 0, -rt.R)):
            with self.assertRaises(ValueError):
                rt.world(*pos)

    def test_disjoint(self):
        runs, n = tr.windows(list(range(-10, 11)), lambda h: 2.2 <= abs(h) <= 4.8)
        self.assertEqual(n, 4)
        self.assertEqual(len(runs), 2)
        for (a, b), (x, y) in zip(runs, [(-4.8, -2.2), (2.2, 4.8)]):
            self.assertTrue(x <= a <= x+.1 and y-.1 <= b <= y)
        self.assertEqual(tr.windows([1, 2], lambda h: 1.1 < h < 1.9), ([], 0))

    @patch("acquire.time.sleep")
    def test_fail_closed(self, sleep):
        session = MagicMock()
        response = session.get.return_value.__enter__.return_value
        for status in (200, 206):
            response.status_code = status
            response.headers = {"Content-Range": "bytes 0-5064/528929736"}
            with self.assertRaises(ValueError):
                net.section(session, "dummy", 0, 5064, 528929736)
            response.raw.read.assert_not_called()

    def test_records(self):
        rows = tr.coordinates(rt.HERE/"track_windows.csv")
        lin = json.loads((rt.HERE/"linearization.json").read_text())
        self.assertEqual(len(rows), 154)
        for r in rows:
            item = lin[r["date"]+"/"+r["row"]]
            A = rt.np.array(item["A_px_m"])
            self.assertAlmostEqual(item["z_observability_px_per_m"]*item["z_noise_m_per_px"], 1.)
            self.assertLess(rt.np.linalg.norm(rt.np.linalg.pinv(A)@A-rt.np.eye(3)), 1e-12)
        with (rt.HERE/"geometry_samples.csv").open(encoding="utf8") as f:
            r = [p for p in csv.DictReader(f) if p["height_m"] == "0"]
        self.assertEqual([p["probe"] for p in r if min(p["ok1"], p["ok2"]) == "0"], ["catalogue"])


if __name__ == "__main__":
    unittest.main()
