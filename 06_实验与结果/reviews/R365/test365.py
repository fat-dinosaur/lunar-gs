"""不读取任何实测文件的验收。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score365 import NAMES, archive, assemble, pair, panels, row, scoring, score333


class Synthetic(unittest.TestCase):
    def test_cap_and_missing(self):
        a = np.array([1., 5., np.nan, np.nan, 5., 2.])
        b = np.array([2., np.nan, 5., np.nan, 3., 1.])
        item = pair(a, b, np.full(6, 2.))
        self.assertEqual([item[k] for k in ("better", "worse", "tie")], [1, 1, 4])
        self.assertEqual([item[k] for k in ("both", "added", "lost", "neither")], [3, 1, 1, 1])
        self.assertEqual(item["gain_mm"], 0.)
        self.assertLess(item["raw_shared_gain_mm"], 0.)
        self.assertEqual(item["new_gt1m"], 1)

    def test_detail_support(self):
        mask = np.ones((1, 9), bool)
        taps = scoring.indices(mask, (0, 1, 4))
        z = np.arange(9, dtype=float).reshape((1, 9))
        z[0, 3] = np.nan
        self.assertEqual(scoring.contrast(z, taps)[0], 0)
        self.assertEqual(len(scoring.indices(np.isfinite(z), (0, 1, 4))[0]), 0)
        self.assertEqual(scoring.edge4(z, z, np.isfinite(z))["n"], 4)

    def test_all_arms(self):
        # 用 731 条互隔的线段和一个单点制造三个计数，不涉及真实参考。
        sh = (385, 1281)
        ix = np.indices(sh)
        z = 4+.01*((ix[1] % 7)-3)
        roi = np.zeros(sh, bool)
        roi[20:84, 50:825] = True
        roi[160:224, 50:825] = True
        fine = np.zeros(sh, bool)
        length, extra = divmod(50702, 731)
        for j in range(731):
            v = 20+j//6+(76 if j//6 >= 64 else 0)
            u = 50+120*(j % 6)
            fine[v, u:u+length+int(j < extra)] = True
        fine[223, 823] = True
        main = fine.copy()
        main.flat[np.flatnonzero(roi & ~fine)[:75660-50703]] = True
        fb = scoring.FB_T11
        old = np.where(main, np.where(fine, fb/z, fb/(z+1.2)), np.nan)
        windows = dict(pooled=roi, **{"480": roi & (ix[0] < 100), "672": roi & (ix[0] >= 100)})
        scene = score333.Scene(left=z*0, right=z*0, vl=roi, vr=roi, q=roi, tt=roi,
                               z=z, d=fb/z, original=old, windows=windows)
        maps = {method: np.where((ix[1]+j) % 89, fb/(z+.004*j), np.nan)
                for j, method in enumerate(NAMES)}
        maps["legacy"] = old
        rows = []
        for band in ("480", "672", "pooled"):
            p, scores, verdict = panels(scene, maps, band)
            assemble(p, maps, scores, verdict, band, rows)
        for name in ("legacy", "zer"):
            rows.append(row("check", name, "closure", dict(n=0, max_abs_mm=0., delta_count=0)))
        for scope in ("main", "tt", "fine"):
            r = next(q for q in rows if q["kind"] == "pair" and q["method"] == "ablation"
                     and q["scope"] == scope)
            for prefix in ("slot_", "origin_", "reset_"):
                rows.append(dict(r, kind="cut", part=prefix+"artificial"))
        result = archive.summary(archive.parse(archive.table(rows)))
        for k in ("selection_screen", "screen", "failed", "preservation", "unresolved"):
            self.assertEqual(result[k], verdict[k])
        with self.assertRaises(ValueError):
            archive.summary(rows+rows[:1])


if __name__ == "__main__":
    unittest.main()
