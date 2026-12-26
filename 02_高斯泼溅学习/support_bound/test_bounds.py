"""Independent small counterexamples and discrete enumeration. One CPU computation thread."""
import one_cpu

import csv
from itertools import combinations, product
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

from bounds import (depth, extent, footprint, gap, interval, mode_cost, quantile,
                    rays, readouts, shared_quantile, tv_ranges)


class Support(unittest.TestCase):
    def test_finite_kernel_and_tile_halo(self):
        z = np.arange(49).reshape(7, 7)
        h, w = footprint(z, np.zeros_like(z))
        self.assertEqual(np.count_nonzero(w[0, 0]), 9)
        self.assertEqual(np.count_nonzero(w[3, 3]), 25)
        self.assertEqual(min(h[3, 3][w[3, 3] > 0]), z[1, 1])
        self.assertEqual(max(h[3, 3][w[3, 3] > 0]), z[5, 5])
        self.assertLess(w[3, 3].sum(), 1.)

    def test_invalid(self):
        for mass in ([0., 0.], [-1., 2.], [1., np.nan]):
            with self.assertRaises(ValueError):
                rays([[1., 0.]], [mass])
        with self.assertRaises(ValueError):
            extent(*rays([[1., 0.]], [[1, 1]]), .6)
        with self.assertRaises(ValueError):
            interval(np.array([0.]), np.array([1.]), np.array([True]))

    def test_subset_extrema_enumeration(self):
        # All nonempty subsets, retaining the original weight ratios, 7**4 outputs per rule.
        h, p = rays([[3, 4, 0], [0, 2, 4], [-1, 1, 5], [-2, 0, 3]],
                    [[4, 2, 1], [1, 2, 1], [2, 2, 2], [1, 1, 4]])
        rim = np.array([True, True, False, False])
        ref = interval(*extent(h, p), rim)
        predictions = []
        for use in product([0, 1], repeat=3):
            if not sum(use):
                continue
            z, v = rays(h, p*use)
            predictions.append({**readouts(z, v), "q": quantile(z, v, .75)})
        for key in predictions[0]:
            settings = np.array(list(product(*(set(r[key][i] for r in predictions)
                                               for i in range(len(h))))))
            d = np.median(settings[:, rim], 1)-np.median(settings[:, ~rim], 1)
            assert_allclose((d.min(), d.max()), ref)

    def test_independent_vs_shared(self):
        rim = np.array([True, False])
        h, p = rays([[2, 0], [2, 0]], [[1, 1], [1, 1]])
        self.assertEqual(interval(*extent(h, p), rim), (-2, 2))
        self.assertEqual([x[0] for x in shared_quantile(h, p, rim)], [0., 0.])
        # Every fixed common q and every global subset yields the same two heights.
        for read in readouts(h, p).values():
            self.assertEqual(depth(read, rim), 0.)

    def test_shared_q_interior_and_ties(self):
        h, p = rays([[2, 0], [2, 0]], [[3, 1], [1, 3]])
        rim = np.array([True, False])
        lo, hi = shared_quantile(h, p, rim)
        self.assertEqual((lo[0], hi[0]), (0, 2))
        self.assertEqual(hi[1], .75)
        for q, expected in ((.25, 0), (.2500001, 2), (.75, 2), (1., 0)):
            self.assertEqual(depth(quantile(h, p, q), rim), expected)

    def test_discrete_hole(self):
        h, p = rays([[2, 0], [0, 0]], [[1, 1], [1, 0]])
        limits = interval(*extent(h, p), np.array([True, False]))
        self.assertEqual(gap(.6, limits), 0)
        # Singleton selection and the original pair mean only attain 0, 1 or 2.
        self.assertEqual(min(abs(.6-x) for x in (0, 1, 2)), .4)

    def test_infinite_tail_and_threshold(self):
        h, p = rays([[10, 0], [0, 0]], [[1.e-9, 1], [1, 0]])
        rim = np.array([True, False])
        self.assertEqual(interval(*extent(h, p), rim)[1], 10.)
        self.assertEqual(interval(*extent(h, p, .01), rim)[1], 0.)
        self.assertLess(depth(readouts(h, p)["mean"], rim), 1.e-7)

    def test_context_and_geometry(self):
        rim = np.array([True, False])
        z = np.array([0., 0.])
        self.assertEqual(interval(z, z, rim), (0, 0))
        self.assertEqual(depth(np.where(rim, z, z-1.), rim), 1.)
        n = np.array([1., 0., 1.])
        height = lambda normal: -normal[0]/normal[2]
        self.assertEqual(height(n), height(-n))
        self.assertEqual(height(n), -1.)
        self.assertEqual(height(np.array([1., 0., .01])), -100.)


class Perturbations(unittest.TestCase):
    def test_tv_enumeration(self):
        # Independent oracle on integer masses. Extremal means lie on this grid.
        # Modes are checked separately because ties can require non-grid transfers.
        h, p = rays([[4, 1, -2]], [[3, 1, 4]])
        for k in range(9):
            all_p = np.array([x for x in product(range(9), repeat=3) if sum(x) == 8])/8
            allowed = all_p[abs(all_p-p).sum(1) <= 2*k/8]
            for q in (.25, .5, .75, 1.):
                ans = tv_ranges(h, p, k/8, q)
                means = allowed @ h[0]
                quant = h[0, (allowed.cumsum(1) < q).sum(1)]
                for name, val in (("mean", means), ("quantile", quant)):
                    assert_allclose(np.ravel(ans[name]), [val.min(), val.max()])

    def test_mode_threshold(self):
        h, p = rays([[3, 1]], [[3, 1]])
        cost, first = mode_cost(p)
        assert_allclose(cost, [[0, .25]])
        self.assertFalse(first[0, 1])
        assert_allclose(np.ravel(tv_ranges(h, p, .25)["mode"]), [3, 3])
        assert_allclose(np.ravel(tv_ranges(h, p, .250001)["mode"]), [1, 3])
        h, p = rays([[3, 1]], [[1, 3]])
        assert_allclose(np.ravel(tv_ranges(h, p, .25)["mode"]), [1, 3])

    def test_mode_water_level(self):
        p = np.array([[.4, .35, .2, .05]])
        costs, _ = mode_cost(p)
        level = (.4+.35+.05)/3
        self.assertAlmostEqual(costs[0, -1], level-.05)
        # Minimum over independent candidate winning levels, not the sorted formula.
        levels = np.linspace(.05, .4, 35001)
        needs = np.maximum(levels-.05, np.maximum(0., p[0, :-1]-levels[:, None]).sum(1))
        self.assertLessEqual(abs(costs[0, -1]-needs.min()), 2.e-5)

    def test_small_perturbation_flips(self):
        h, p = rays([[10., 0]], [[.500001, .499999]])
        ranges = tv_ranges(h, p, .000002)
        for method in ("quantile", "mode"):
            assert_allclose(np.ravel(ranges[method]), [0, 10])
        self.assertLess(np.ptp(ranges["mean"]), .00005)

    def test_fixed_and_arbitrary_masks(self):
        z = np.array([3, 2, 1, 0, -1, -2, -3])
        u = z + np.array([0, .1, 0, .3, 0, .5, 0])
        rim = np.arange(7) < 3
        bounds = interval(z, u, rim, (2, 3))
        results = []
        for r, f in product((2, 3), (3, 4)):
            for a, b in product(combinations(range(3), r), combinations(range(3, 7), f)):
                sel = list(a+b)
                results.append(interval(z[sel], u[sel], rim[sel]))
        assert_allclose(bounds, (min(x[0] for x in results), max(x[1] for x in results)))

    def test_mask_relaxation_can_be_loose(self):
        rim = np.array([True, True, False])
        z = np.array([0., 2., 0.])
        ref = z + np.array([1., 1., 0.])
        # Same chosen rim pixel always leaves 1 m error, but independent ranges overlap.
        self.assertEqual(interval(z, z, rim, (1, 1)), (0., 2.))
        self.assertEqual(interval(ref, ref, rim, (1, 1)), (1., 3.))
        self.assertEqual(depth(ref, rim)-depth(z, rim), 1.)


class Evidence(unittest.TestCase):
    def test_masks_bounds_and_coverage(self):
        with Path(__file__).with_name("controlled.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 32)
        wide = [x for x in rows if x["kind"] == "P" and x["view"] == "large"]
        self.assertEqual(len(wide), 24)
        self.assertEqual(sum(x["wide_measured"] == "1" for x in wide), 16)
        for x in rows:
            r = {k: float(v) for k, v in x.items() if v and k not in ("kind", "view", "strict")}
            self.assertEqual(r["common"], 2304)
            self.assertLessEqual(r["subset_hi_m"], r["any75_hi_m"] + 1.e-8)
            self.assertLessEqual(r["subset_hi_m"], r["global_span_m"] + 1.e-8)
            self.assertLessEqual(r["strong_hi_m"], r["subset_hi_m"] + 1.e-8)
            self.assertLessEqual(r["q_hi_m"], r["subset_hi_m"] + 1.e-8)
            self.assertAlmostEqual(gap(r["truth_m"], (r["subset_lo_m"], r["subset_hi_m"])),
                                   r["gap_m"], places=8)
            if x in wide:
                self.assertGreater(r["min_peak"], .55)
                self.assertEqual(r["median_m"], r["mode_m"])
                self.assertGreater(r["any75_gap_m"], .10)
                if x["wide_measured"] == "1":
                    self.assertGreater(r["counts_gap_m"], .10)
                else:
                    self.assertNotIn("counts_gap_m", r)

    def test_readout_can_succeed_on_nonflat_support(self):
        # Positive control. The formula does not force failure on every field.
        rim = np.array([True, True, False, False])
        h, p = rays([[1., 0.], [1., 0.], [0., -1.], [0., -1.]], [[1., 1.]]*4)
        self.assertEqual(interval(*extent(h, p), rim), (0., 2.))
        self.assertEqual(depth(readouts(h, p)["mean"], rim), 1.)
        self.assertEqual(depth(np.where(rim, h[:, 0], h[:, 1]), rim), 2.)


if __name__ == "__main__":
    unittest.main()
