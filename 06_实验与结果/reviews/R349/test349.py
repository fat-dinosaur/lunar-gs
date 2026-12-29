"""R349　不读原件的合成边界测试与归档守恒检查。"""
import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit349 import HERE, PAIRS, compare, edge_ids, gate, measure, stats
from locks import BASE, CX, CY, F, FB, W, checked, locate


class Test349(unittest.TestCase):
    def test_coordinates(self):
        z = FB/173
        root = np.array([[(620-CX)*z/F, (166-CY)*z/F, z]])
        key, d, _ = locate(root)
        self.assertEqual(int(key[0]), 166*W+620)
        self.assertEqual(int(d[0]), 173)
        self.assertAlmostEqual(CX+F*(root[0, 0]-BASE)/z, 447)
        for wrong in (np.vstack([root]*2), root+[.0005, 0, 0], -root):
            with self.assertRaises(ValueError):
                locate(wrong)
        with self.assertRaises(ValueError):
            checked(HERE/"PLAN.md", "0"*64)

    def test_classification(self):
        s = dict(ref=np.ones(9)*4, d=np.ones(9)*FB/4)
        a = measure(np.array([3, 5, 2.99, 5.01, 4., 4., 4., np.nan, 4.]), s,
                    np.array([.5, .49, .01, 1., 0., 1.01, .5, .8, np.nan]))
        m = np.ones(9, bool)
        self.assertEqual(a["code"].tolist(), [3, 3, 1, 2, 0, 0, 4, 0, 0])
        self.assertIsNone(stats(a, m)["complete_mm"])
        self.assertEqual(stats(a, m)["half"], 3)
        b = measure(np.full(9, 4.), s, disparity=s["d"]+1)
        self.assertEqual(compare(a, b, m)["recover"], 6)
        # 封顶均值下降，未截断均值上升。
        ref = dict(ref=np.full(2, 4.), d=np.full(2, FB/4))
        flow = compare(measure(np.array([5.1, 5.1]), ref),
                       measure(np.array([4., 7.]), ref), np.array([True, True]))
        self.assertGreater(flow["cap_gain_mm"], 0)
        self.assertLess(flow["abs_gain_mm"], 0)

    def test_edges_and_gate(self):
        s = dict(v=np.array([1, 2, 2, 2]), u=np.array([W-1, 3, 5, 7]))
        p, q = edge_ids(s, np.ones(4, bool))
        self.assertEqual((p.tolist(), q.tolist()), ([1], [3]))
        a = dict(n=100, half=100, cap_mm=100., failure=10, x4_n=40, x4_cap_mm=2.)
        b = dict(a, half=99, cap_mm=98.)
        self.assertTrue(all(gate(a, b).values()))
        self.assertFalse(gate(a, dict(b, cap_mm=98.01))["two_pct"])

    def test_tables(self):
        root = json.loads((HERE/"roots.json").read_bytes())
        effect = json.loads((HERE/"effects.json").read_bytes())
        with (HERE/"views.csv").open(encoding="utf8") as f:
            data = {(v["arm"], v["stage"]): v for v in csv.DictReader(f)}
        self.assertEqual(len(data), 25)
        for row in data.values():
            self.assertEqual(sum(int(row[k]) for k in ("miss", "near", "far", "middle", "fine")), 75660)
            if not int(row["miss"]):
                self.assertAlmostEqual(sum(float(row[k]) for k in
                                           ("cap_mm", "near_excess_mm", "far_excess_mm")),
                                       float(row["complete_mm"]))
        groups = ("added", "removed", "changed", "fixed", "neither")
        self.assertEqual(sum(root["centers"]["pooled"][g]["flow"]["n"] for g in groups), 75660)
        for name, (l, r) in PAIRS.items():
            out = effect["pairs"][name]
            for t in ("init", "mid", "final"):
                pair = out[t]
                mat = np.array(pair["main"]["transfer"])
                self.assertTrue(np.array_equal(mat, np.sum([pair[k]["transfer"] for k in groups], 0)))
                for arm, counts in ((l, mat.sum(1)), (r, mat.sum(0))):
                    self.assertEqual(counts.tolist(), [int(data[arm, t][k])
                                                       for k in ("miss", "near", "far", "middle", "fine")])
                difference = float(data[l, t]["cap_mm"])-float(data[r, t]["cap_mm"])
                for split in (groups, ("upper", "lower"), ("within7", "outside7"),
                              ("init_same", "init_other")):
                    self.assertAlmostEqual(sum(pair[g]["contribution_mm"] for g in split), difference)
        c = root["centers"]["pooled"]
        self.assertEqual(c["changed"]["flow"]["n"], root["center_changes"]["depth"])
        self.assertEqual(c["all"]["paths"]["fine"]-c["all"]["local"]["fine"],
                         c["changed"]["flow"]["fine_gain"]-c["changed"]["flow"]["fine_loss"]
                         + c["added"]["paths"]["fine"]-c["removed"]["local"]["fine"])


if __name__ == "__main__":
    unittest.main()
