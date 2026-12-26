"""Analytic counterexamples and toy ballots. No protected inputs or formal replay."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import os
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"R105")]
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
          "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.update(MKL_CBWR="AVX2", MKL_DYNAMIC="FALSE")
import numpy as np

import measure as m
import vote
from shape import summarise  # comparison target only


class Geometry(unittest.TestCase):
    def test_global_only(self):
        z = np.zeros((65, 65))
        z[32, 0], z[32, -1] = -23237.5/1024, 23237.5/1024
        np.testing.assert_allclose(m.geometry(z)[2:]*2**20, [50548/797, 8], rtol=1e-13)

    def test_disk(self):
        for k, edges in zip(range(16, 21), (30, 14, 8, 2, 0)):
            z = np.zeros((65, 65))
            z[32, [32-k, 32+k]] = 9.
            z[32, [2, 62]] = -9.
            expected = [324/4225, 126/7434, (162 if k == 16 else 0)/797, edges/1594]
            for grid in (z, z.T):
                np.testing.assert_allclose(m.geometry(grid), expected, atol=1e-15)

    def test_directional_loss(self):
        u, v = ((np.indices((65, 65))-32)/32.)**2
        for x, base, trial, shape, strict in (
                (u+v, .2*(u+v), u, 1, 0), (u, .9*u+.5*v, .8*u, 0, 1),
                (u, .9*u+2*v, -.1*u, 0, 0)):
            arr = np.stack((base, trial))
            shape_cols = m.morphology(x, arr)
            a, b = np.column_stack((m.geometry(arr-x), shape_cols))
            flags = m.flags(a, b)
            self.assertEqual((flags["useful"], flags["shape"], flags["lossy"]), (1, shape, strict))
            for row, pred in zip(shape_cols, arr):
                orig = summarise(x, pred)
                np.testing.assert_allclose(row[:3], [orig["truth_detail_rms_m"], orig["aligned_detail_m"],
                                                      orig["unmatched_rms_m"]], atol=1e-13)
            if shape:
                self.assertAlmostEqual(b[6], b[4]/2)

    def test_affine_and_huge_offset(self):
        z = np.zeros((65, 65))
        z[32, 32] = .25
        v = np.indices(z.shape).sum(axis=0)
        a, b, c, p, loss = m.morphology(z, z+1e12)[0]
        self.assertAlmostEqual(a*a, (.25/65)**2*22/25)
        self.assertLess(loss, 1e-25)
        self.assertAlmostEqual(m.morphology(v, z)[0, 0], 0.)
        # Document the frozen implementation's relative zero convention.
        extreme = summarise(z, z+1e12)
        self.assertEqual(extreme["aligned_detail_m"], 0.)
        self.assertGreater(extreme["detail_rmse_m"]**2, 1e-5)
        self.assertLess(m.geometry(z+1e12-z)[0], 1e-5)

    def test_threshold_and_intersection(self):
        self.assertFalse(m.better([1e-8], [0.]))
        self.assertTrue(m.better([100.], [99.]))
        self.assertFalse(m.better([100.], [99.001]))
        base = [1.]*9
        for changed in ((0, 1), (2, 3, 7, 8), (0, 1, 3, 7)):
            trial = [0 if i in changed else 1 for i in range(9)]
            flags = m.flags(base, trial)
            self.assertEqual(flags["central"]+flags["shape"], 0)


class Ballots(unittest.TestCase):
    def example(self):
        # All six tests can pass despite disjoint central and shape gains.
        rows = []
        for i, (g, f, r) in enumerate(product(range(64), m.FAMILIES, m.REGIMES)):
            for method in m.METHODS:
                winner = dict(full=g < 40, calibrated=g >= 40, segment=g < 32, no_phase=g < 36)
                good = f == "crater" and r != "nominal" and winner.get(method, False)
                rows.append(dict(case=f"{i:04d}", group=g, family=f, regime=r, method=method,
                                 useful=int(good), central=int(good and method == "full" and g < 24),
                                 shape=int(good and method == "full" and g >= 24),
                                 lossy=0, worse=int(method == "nominal"), gap=0, miss=0))
        return rows

    def test_disjoint(self):
        groups, votes, support = vote.aggregate(self.example(), 64)
        d = vote.decision(groups, votes, False)
        self.assertTrue(all(d["passed"].values()))
        self.assertEqual(sum(s["n_joint"]+s["same_group"] for s in support), 0)
        self.assertEqual(vote.tail(40, 24), Fraction(552859891708071949, 2**64))
        self.assertEqual(d["sign"]["p"], float(vote.tail(40, 24)))
        self.assertEqual(d["sign"]["reject"], True)

    def test_multiple_failures_one_group(self):
        rows = self.example()
        for x in rows:
            if x["group"] == 5 and x["regime"] == "stress" and x["method"] == "full":
                x["gap"] = 1
        groups, votes, _ = vote.aggregate(rows, 64)
        d = vote.decision(groups, votes, False)
        self.assertEqual(d["failures"], 1)
        self.assertFalse(d["passed"]["H1"])
        self.assertIsNone(d["sign"]["reject"])

    def test_cutoffs(self):
        self.assertAlmostEqual(vote.upper(0, 64), 1-.05**(1/64))
        self.assertEqual(vote.upper(64, 64), 1.)
        self.assertEqual(vote.tail(0, 0), 1)
        self.assertEqual(vote.tail(5, 0), Fraction(1, 32))
        self.assertEqual(vote.tail(0, 5), 1)
        self.assertEqual(vote.tail(3, 1), Fraction(5, 16))
        self.assertEqual(max(vote.tail(i, j) for i in range(65) for j in range(65-i) if i-j >= 16),
                         vote.tail(40, 24))
        rows = self.example()
        for row in rows:
            row["useful"] = int(row["method"] == "full" and row["group"] < 5)
            row["central"] = row["shape"] = 0
        g, v, _ = vote.aggregate(rows, 64)
        d = vote.decision(g, v, False)
        self.assertFalse(d["passed"]["H2"])
        self.assertTrue(d["sign"]["reject"])
        self.assertEqual(d["pairs"]["calibrated"]["ties"], 59)

    def test_identity(self):
        rows = self.example()
        for bad in (rows[:-1], rows+[rows[-1]], [dict(rows[0], case="0003")]+rows[1:]):
            with self.assertRaises(ValueError):
                vote.aggregate(bad, 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
