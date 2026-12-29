"""Small synthetic adversaries, exhaustive tests and public certificates."""
import csv
from itertools import product
from math import lcm
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from budget import Budget, Frontier, UNIT, isum, ticks
from ceiling import local, nearest
from source import FB


def rows(label):
    with (ROOT/(label+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Theory(unittest.TestCase):
    def test_coupled_endpoints(self):
        z = np.array([10., 10.])
        before, after = np.array([10.02, 10.02]), np.array([10.01, 9.99])
        self.assertTrue(np.all(abs(FB/z-FB/before) < 1))
        self.assertTrue(np.all(abs(z-before) > abs(z-after)))
        self.assertGreater(abs(np.diff(z-after)[0]), abs(np.diff(z-before)[0]))

    def test_common_closure(self):
        # A finite proof by exhaustion for a tiny nonsymmetric case.
        y = np.array([1., 4., 6.])
        e = np.array([[abs(z-u) for u in (1, 2, 8)] for z in y])
        optimum = np.min(e, axis=1)
        def metrics(a):
            return np.array([a[1]/3+a[0]*2/3, np.sum(a), (a > 1).sum(), a[2],
                             np.array([1, 2, 2]) @ (a > 1)])
        for choices in product(range(3), repeat=3):
            a = e[np.arange(3), choices]
            self.assertTrue((metrics(optimum) <= metrics(a)).all())

    def test_projection_and_empty_intersection(self):
        d = (np.array([10., 11., 13.]), np.array([12., 14., np.nan]))
        ref = np.array([12., 12., 10.])
        clipped = local(d, ref, 1.)
        self.assertEqual((abs(d[0]-d[1]) > 2).tolist(), [False, True, False])
        self.assertEqual(clipped[0].tolist(), [11., 12., 12.])
        self.assertEqual(nearest(FB/ref, clipped).tolist(), [12., 12., 12.])

    def test_missing_and_tie(self):
        a = (np.array([11., np.nan, np.nan]), np.array([13., 9., np.nan]))
        pick = nearest(FB/np.array([12., 7., 9.]), a, metric="disparity")
        self.assertEqual(pick[0], 11.)
        self.assertEqual(pick[1], 9.)
        self.assertTrue(np.isnan(pick[2]))

    def test_disparity_fine_is_not_monotone(self):
        # fb=1000 here. A point nearer in m can lie just outside 1 px.
        self.assertLess(10-9.9, 10.101-10)
        self.assertGreater(1000/9.9-100, 1)
        self.assertLess(100-1000/10.101, 1)

    def test_ticks_are_lossless(self):
        x = np.array([0., 1/UNIT, 1., 10., 2**-25, np.nextafter(1., 2.)])
        self.assertTrue(np.array_equal(ticks(x)/UNIT, x))
        for invalid in (0.5/UNIT, np.nan, -1, 300):
            with self.assertRaises(ValueError):
                ticks(np.array([invalid]))
        y = np.full(100000, 3*UNIT-1, dtype=np.int64)
        y[::4] *= -1
        self.assertEqual(isum(y), sum(map(int, y)))

    def test_heap_order_exact_ties(self):
        w = Budget.__new__(Budget)
        w.saving = np.array([10, 30, 0, 3, 1, 3, 2, 7, 6, 3], dtype=np.int64)
        w.codes = np.array([0, 0, 1, 1, 2, 1, 0, 0, 1, 1])
        w.weights_by_code = [0, 2**110 + 1, 3*(2**110 + 1)]
        w.value = np.array([0, 0, 2, 1, 0, 1, 2, 1, 1, 2], dtype=np.int8)
        mask = w.saving > 0
        oracle = sorted(np.flatnonzero(mask), key=lambda i: (-w.gain(i), -w.value[i],
                                                               -w.saving[i], i))
        for k in range(1, len(mask)+1):
            self.assertEqual(w.order(mask, cap=k), oracle[:k])

    def test_all_four_address_frontiers(self):
        # 9^4 joint score assignments. 5 budgets and 10 minima each.
        for points in product(list(product(range(3), range(3))), repeat=4):
            gain, count = zip(*points)
            orders = [sorted([k for k in range(4) if count[k] == c],
                             key=gain.__getitem__, reverse=True) for c in range(3)]
            f = Frontier(orders, gain.__getitem__, 4)
            options = []
            for b in product(range(2), repeat=4):
                ix = [i for i in range(4) if b[i]]
                options.append((len(ix), sum(gain[i] for i in ix), sum(count[i] for i in ix)))
            for budget in range(5):
                for need in range(10):
                    best = max(((v, c) for n, v, c in options if n <= budget and c >= need),
                               default=None)
                    result = f.point(budget, need)
                    self.assertEqual(None if result is None else result[:2], best)


class PublicEvidence(unittest.TestCase):
    def test_denominators(self):
        u = rows("coverage")
        self.assertEqual(len(u), 54)
        for domain, n, m in (("TT", 815255, 1348608), ("all", 865435, 1420202)):
            kept = [r for r in u if r["domain"] == domain]
            self.assertEqual(sum(int(r["union"]) for r in kept), n)
            self.assertEqual(sum(int(r["both"]) for r in kept), m-n)
        for r in rows("strips"):
            self.assertEqual(int(r["row0"])-int(r["top"]), 16)
            self.assertEqual(int(r["coarse_switch"])+int(r["fine_switch"]), 0)

    def test_independent_counts(self):
        targets = {"TT": [(3279, 2771, 13.7163214617), (3342, 2803, 12.2664679595),
                          (3276, 2769, 9.8729625439), (2779, 2277, 9.4192965879)],
                   "all": [(15031, 12761, 13.6821606582), (15092, 12792, 12.3905362769),
                           (15020, 12755, 9.8591547403), (13881, 11650, 9.4227973752)]}
        data = {(r["domain"], r["action"]): r for r in rows("ceiling")}
        for domain, exp in targets.items():
            for name, (a, b, c) in zip(("D", "P", "DP", "DPH"), exp):
                row = data[domain, name]
                self.assertEqual((int(row["gt1"]), int(row["union_gt1"])), (a, b))
                self.assertAlmostEqual(float(row["fine_mean_mm"]), c, places=8)

    def test_dual_checks(self):
        den = [int(r["fine"]) for r in rows("pairs")
               if r["domain"] == "TT" and r["action"] == "own_D"]
        dual = {r["menu"]: r for r in rows("dual")}
        for r in rows("proof"):
            proof = dual[r["menu"]]
            k, t, slack = map(int, (proof["k"], proof["cut"], proof["excess"]))
            self.assertEqual(int(r["scale_mm"]), 60*lcm(*den)*UNIT)
            self.assertEqual(int(r["before"]), 10000*((k-1)*t+slack))
            self.assertEqual(int(r["after"]), 10000*(k*t+slack))
            self.assertLess(int(r["before"]), int(r["target"]))
            self.assertGreaterEqual(int(r["after"]), int(r["target"]))

    def test_joint_counts(self):
        ws = rows("witness")
        for r in rows("budget"):
            chosen = [s for s in ws if s["scope"] == r["scope"] and s["menu"] == r["menu"]
                      and ((r["scope"] == "pool") == (s["check"] == "pool"))]
            need = sum(max(0, int(s["union_gt1_old"])-int(s["union_gt1_cap"])-
                           int(s["repair_fine_max"])) for s in chosen)
            self.assertEqual(need, int(r["outside_floor"]))
            if r["status"] == "impossible":
                self.assertTrue(any(int(s["impossible_any_k"]) for s in chosen))
                continue
            self.assertEqual(int(r["k_if_proved"]), int(r["k_fine"])+need)
            self.assertEqual(sum(int(s["changed"]) for s in chosen), int(r["k_if_proved"]))
            self.assertTrue(all(int(s["union_ok"]) for s in chosen))
            self.assertLessEqual(float(r["worst_delta_PC_mm"]), 1)
            self.assertLessEqual(float(r["six_mm"]), 14.8089438228+.1)
            self.assertLessEqual(10*int(r["rep_gt1"]), 3*47893)

    def test_counterexamples(self):
        for row in rows("examples"):
            depths = [float(row[k+"_z"]) for k in "ab"]
            e, b = ([1000*(FB/float(row[k+"_"+term])-z) for k, z in zip("ab", depths)]
                    for term in ("depth_pick", "other"))
            self.assertTrue(all(abs(x) < abs(y) for x, y in zip(e, b)))
            if row["case"].startswith("edge"):
                gap = abs(e[1]-e[0])-abs(b[1]-b[0])
            else:
                truth = FB/depths[0]
                self.assertGreater(abs(float(row["a_depth_pick"])-truth),
                                   abs(float(row["a_other"])-truth))
                gap = abs(b[0])-abs(e[0])
            self.assertAlmostEqual(gap, float(row["gap_mm"]), places=6)

    def test_h_adds_mostly_singletons(self):
        src = rows("source_gain")
        copies = sum(int(r["starts"])*int(r["H_rescues_DP"]) for r in src)
        self.assertEqual(copies, 3276-2779)
        self.assertEqual(sum(int(r["H_rescues_DP"]) for r in src if r["starts"] == "1"), 487)
        self.assertEqual(sum(int(r["H_used_witness"]) for r in src), 961-725)

    def test_conflicts_require_a_real_constraint(self):
        tt = [r for r in rows("limits") if r["domain"] == "TT"]
        self.assertEqual(sum(int(r["empty_intersection_DP"]) for r in tt), 474237)
        self.assertEqual(sum(int(r["lock_D_infeasible"]) for r in tt), 211942)
        values = {r["action"]: r for r in rows("ceiling") if r["domain"] == "TT"}
        self.assertEqual(values["DPH"]["joint"], "1")
        self.assertEqual(values["inter_DPH"]["joint"], "0")
        self.assertEqual(values["DP"]["violates_D_fine"], "0")
        self.assertEqual(values["DP"]["violates_PC_fine"], "0")
        self.assertLess(int(values["DPH"]["gt1"]), int(values["DPH_only_both"]["gt1"]))
        self.assertEqual(int(values["DPH_atmost1"]["both_jumped"]), 0)

    def test_hard_floors(self):
        for r in rows("hard"):
            self.assertEqual(int(r["union_ok"]), 1)
            self.assertEqual(int(r["extra_for_bad"]), int(r["extra_tried"]))
            if r["scope"] == "pool":
                self.assertLessEqual(float(r["avg_delta_PC_mm"]), .1)
                self.assertLessEqual(float(r["worst_delta_PC_mm"]), 1)
                self.assertLessEqual(10*int(r["rep_bad"]), 3*47893)


if __name__ == "__main__":
    unittest.main(verbosity=2)
