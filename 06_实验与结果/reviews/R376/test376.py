"""R376 合成反证、边界、分解守恒。在真实评分前可执行。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score376 import archive, cost, count, evaluate_band, pair, panel_for, row, score333, scoring
from audit376 import outcomes, sides, transitions


class Test376(unittest.TestCase):
    def test_identity_and_gate(self):
        def arm(w, f, d, center, on):
            return dict(w=np.array(w), f=np.array(f), d=np.array(d), center=np.array(center),
                        has=np.isfinite(d), on=np.array(on, bool))
        a = arm([0, 1, 0, -1, -1, 2], [-1, -1, -1, 0, -1, -1],
                [8., 41., 70., 78., np.nan, 22.], [8., 41., 70., 78., np.nan, 22.], [1]*6)
        b = arm([1, 0, 0, 1, -1, -1], [-1, -1, -1, -1, -1, 0],
                [8., 50., 70.1, 88., np.nan, 20.], [8., 50., 70., 88., np.nan, 20.], [0]*6)
        data = transitions(a, b, np.ones(6, bool))
        self.assertEqual((data["swap"], data["distinct"], data["coincident"],
                          data["same_slot_move"], data["both_missing"]), (2, 1, 1, 1, 1))
        self.assertTrue(np.all(sum(x.astype(int) for x in outcomes(a, b).values()) == 1))
        self.assertEqual(count(sides(a["on"], b["on"])["first"]), 6)
        self.assertTrue(archive.action(100, 1, 0)["pass_one"])
        self.assertTrue(archive.action(200, 200, 200)["pass_one"])
        loss = pair(np.full(200, 5.), np.full(200, 4.), np.full(200, 4.))
        self.assertEqual(loss["gain_mm"], -1000.)
        self.assertFalse(archive.action(101, 1, 1)["pass_one"])

    def test_counterexamples(self):
        # 补答可掩盖同答退步。
        first, second = np.array([0., .2]), np.array([np.nan, 0.])
        ref = np.zeros(2)
        d = pair(first, second, ref)
        self.assertTrue(d["gain_mm"] > 0 > d["paired_gain_mm"])
        self.assertAlmostEqual(cost(first, second, ref, np.array([True, False]))["share_mm"], 500)
        stat = dict(n=2, missing=0, fail=0, fine_hits=2, capped_mm=10., complete_mae_mm=10.)
        base = {k: stat.copy() for k in archive.REGIONS}
        bad = {k: stat.copy() for k in archive.REGIONS}
        self.assertFalse(archive.decision(base, bad, d)["passed"])
        d.update(paired_gain_mm=1e-8)
        self.assertFalse(archive.decision(base, bad, d)["passed"])
        d.update(paired_gain_mm=1.1e-8)
        self.assertTrue(archive.decision(base, bad, d)["passed"])
        bad["tt"]["missing"] = 1
        self.assertFalse(archive.decision(base, bad, d)["passed"])
        center = 127.+3*2.**-46
        self.assertEqual((center+1.)-center, 1.+2.**-46)

    def test_table(self):
        # 人工横条制造旧口径分母。参考本身平坦，无实测盘读入。
        h, w = 385, 1281
        y, x = np.indices((h, w))
        fine = np.zeros_like(y, bool)
        for j in range(731):
            v = 20+j//6+(76 if j//6 >= 64 else 0)
            u = 50+120*(j % 6)
            fine[v, u:u+69+int(j < 263)] = True
        fine[223, 823] = True
        roi = np.zeros_like(fine)
        roi[20:84, 50:825] = roi[160:224, 50:825] = True
        # 仅构造三个历史计数。全地形与起伏只考查两带加和，不复原真实位置。
        main = fine.copy()
        main.flat[np.flatnonzero(roi & ~fine)[:75660-count(fine)]] = True
        z, fb = np.ones_like(y, dtype=float)*5, scoring.FB_T11
        old = np.where(main, np.where(fine, fb/z, fb/7.), np.nan)
        windows = dict(pooled=roi, **{"480": roi & (y < 100), "672": roi & (y >= 100)})
        scene = score333.Scene(left=z*0, right=z*0, vl=roi, vr=roi, q=roi, tt=roi,
                               z=z, d=fb/z, original=old, windows=windows)
        maps = {m: np.where((x+j) % 101, fb/(z+.001*j), np.nan)
                for j, m in enumerate(archive.ALL)}
        maps["legacy"] = old
        rows = []
        for band in ("480", "672", "pooled"):
            panel = panel_for(scene, band)
            evaluate_band(panel, band, maps, rows)
        data = archive.parse(archive.table(rows))
        self.assertEqual(len(data), len(rows))
        for scope in archive.REGIONS:
            sub = [r for r in data if r["kind"] == "score" and r["method"] == "trained"
                   and r["scope"] == scope]
            self.assertEqual(len(sub), 3)
            for k in ("n", "answered", "missing", "gt1_answered"):
                self.assertEqual(sub[2][k], sub[0][k]+sub[1][k])
        with self.assertRaises(ValueError):
            archive.summarize(data+data[:1])


if __name__ == "__main__":
    unittest.main()
