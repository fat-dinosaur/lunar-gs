"""小型合成自检及已导出的固定分母表验算。"""
import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import State, change
from inputs import ARMS, BASE, CX, CY, F, FB, HERE, W, locate
from mix import block


class Diagnostic(unittest.TestCase):
    def test_sign_and_address(self):
        z = FB/129
        a = np.array([[(605-CX)*z/F, (163-CY)*z/F, z]])
        key, d, _ = locate(a)
        self.assertEqual(key[0], 163*W+605)
        self.assertEqual(d[0], 129)
        self.assertAlmostEqual(CX + F*(a[0, 0]-BASE)/z, 476)
        for x in (np.vstack([a, a]), -a, a+[.0005, 0, 0]):
            with self.assertRaises(ValueError):
                locate(x)

    def test_inclusive(self):
        z = np.array([3., 5., 2.99, 5.01, 4., 4., 4., 4., np.nan, 4.])
        s = {"ref": np.full(10, 4.), "d": np.full(10, FB/4)}
        a = State(s, z, np.array([1., 1., 1., 1., 0., 1.01, .49, .5, 1., np.nan]))
        self.assertEqual(a.code.tolist(), [3, 3, 1, 2, 0, 0, 4, 4, 0, 0])
        self.assertEqual(a.half.sum(), 5)
        self.assertEqual(a.loss.sum(), 8)
        b = State(s, np.full(10, 4.), d=s["d"]+1)
        self.assertEqual(change(np.ones(10, bool), a, b)[0][4], 4)

    def test_two_layers(self):
        # 邻根距三像素，左投影方差为 4+0.3。
        z = FB/np.array([250., 80.])
        c, h = .40, .49*np.exp(-9/8.6)
        ref = z[::-1]
        out = block(np.array([[h, c], [c, h]]), z, ref)
        self.assertTrue(np.allclose(out["alpha"], c+h-c*h))
        self.assertTrue(np.all(out["alpha"] >= .5))
        self.assertLess(out["z"][0]-ref[0], -1)
        self.assertGreater(out["z"][1]-ref[1], 1)
        self.assertAlmostEqual(out["near_removed"][0], ref[0])
        self.assertAlmostEqual(out["far_removed"][1], ref[1])
        self.assertTrue(np.all(out["plain"] >= out["z"]))

    def test_counts(self):
        with (HERE/"slices.csv").open(encoding="utf8", newline="") as f:
            records = list(csv.DictReader(f))
        index = {(r["arm"], r["band"], r["part"], r["stage"]): r for r in records}
        self.assertEqual(len(index), len(records))
        data = json.loads((HERE/"audit.json").read_bytes())
        for row in records:
            self.assertEqual(int(row["n"]), sum(int(row[x]) for x in
                                                ("miss", "near", "far", "mid", "fine")))
            self.assertEqual(int(row["fail"]), sum(int(row[x]) for x in ("near", "far", "miss")))
        for t in ARMS:
            for key, steps in data["transitions"][t].items():
                band, part = key.split("_", 1)
                for pair, matrix in steps.items():
                    p, q = pair.split("_")
                    for tag, m in ((p, np.sum(matrix, axis=1)), (q, np.sum(matrix, axis=0))):
                        row = index[t, band, part, tag]
                        self.assertEqual(m.tolist(), [int(row[x]) for x in
                                                      ("miss", "near", "far", "mid", "fine")])
            for tag in ("S", "init", "mid", "final"):
                def value(sub, key):
                    return int(index[t, "all", sub, tag][key])
                for key in ("n", "miss", "near", "far", "fine", "fail"):
                    self.assertEqual(value("root", key)+value("none", key), value("all", key))
                    self.assertEqual(value("off_grid", key)+value("rejected", key), value("none", key))
                    self.assertEqual(sum(value(x, key) for x in ("fixed", "redetect", "reshape",
                                                                  "solid_only", "sheet_only", "neither")),
                                     value("all", key))
        mix = json.loads((HERE/"mixture.json").read_bytes())
        for t, group in mix.items():
            for phase, out in group.items():
                for side in ("near", "far"):
                    self.assertEqual(int(index[t, "all", "all", phase][side]), out["all"][side]["n"])
                    self.assertEqual(sum(out[x][side]["n"] for x in ("good_root", "bad_root", "none")),
                                     out["all"][side]["n"])


if __name__ == "__main__":
    unittest.main()
