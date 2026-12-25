"""Synthetic checks only. Run from 05_算法代码/src with unittest discovery."""

import unittest

import numpy as np

from lunargs.metrics import (
    check_disjoint_groups,
    compare_crater_depths,
    compare_surfaces,
    paired_cluster_bootstrap,
    slope_degrees,
    slope_support,
)


class SurfaceTests(unittest.TestCase):
    def test_coverage_and_paired_errors_have_different_denominators(self):
        # Lost the last in-target reference. B also misses the hard point.
        ref = [10, 20, 30, np.nan, 99]
        predictions = {"A": [11, 18, 40, 8, -5], "B": [10, 21, np.nan, 7, -6]}
        scores = compare_surfaces(ref, predictions, target=[True] * 4 + [False])
        self.assertEqual((scores.n_target, scores.n_reference, scores.n_common), (4, 3, 2))
        a, b = scores.methods["A"], scores.methods["B"]
        self.assertEqual((a.n_valid, b.n_valid), (4, 3))
        self.assertEqual((a.coverage, b.coverage), (1, 0.75))
        self.assertEqual(b.reference_coverage, 2 / 3)
        self.assertEqual((a.own.n, b.own.n, a.common.n, b.common.n), (3, 2, 2, 2))
        self.assertAlmostEqual(a.own.mae, 13 / 3)
        self.assertEqual((a.common.bias, a.common.mae), (-0.5, 1.5))
        self.assertAlmostEqual(a.common.rmse, np.sqrt(2.5))
        self.assertAlmostEqual(a.common.p95_abs, 1.95)
        self.assertEqual((b.common.bias, b.common.mae), (0.5, 0.5))

    def test_no_test_alignment_and_no_unsigned_wraparound(self):
        ref = np.array([8, 10, 12], dtype=np.uint16)
        scores = compare_surfaces(ref, {"A": ref - 5, "B": ref + 5}, target=[True] * 3)
        for name, bias in (("A", -5), ("B", 5)):
            s = scores.methods[name].common
            self.assertEqual((s.bias, s.mae, s.rmse), (bias, 5, 5))

    def test_finite_sentinels_need_masks_and_masks_are_not_mutated(self):
        target = np.ones(5, dtype=bool)
        ref_ok = np.array([True, False, True, True, True])
        a_ok = np.array([True, True, False, True, True])
        a = np.array([0, 8, -9999, 3, np.inf])
        scores = compare_surfaces(
            [0, -32768, 2, -np.inf, 4], {"A": a, "B": [0, 1, 2, 3, 4]},
            target=target, reference_valid=ref_ok, valid={"A": a_ok, "B": target},
        )
        self.assertEqual((scores.n_reference, scores.n_common), (3, 1))
        self.assertEqual((scores.methods["A"].coverage, scores.methods["A"].common.mae), (0.6, 0))
        self.assertEqual(scores.methods["B"].own.n, 3)
        self.assertTrue(target.all())
        np.testing.assert_array_equal(ref_ok, [True, False, True, True, True])
        np.testing.assert_array_equal(a_ok, [True, True, False, True, True])
        np.testing.assert_array_equal(a, [0, 8, -9999, 3, np.inf])

    def test_disjoint_support_is_not_zero_error(self):
        scores = compare_surfaces(
            [1, 2], {"A": [1, np.nan], "B": [np.inf, 2]}, target=[True] * 2
        )
        self.assertEqual(scores.n_common, 0)
        for m in scores.methods.values():
            self.assertEqual((m.own.n, m.own.mae, m.coverage), (1, 0, 0.5))
            self.assertEqual(m.common.n, 0)
            self.assertTrue(np.isnan([m.common.bias, m.common.mae, m.common.rmse,
                                     m.common.p95_abs]).all())

    def test_empty_target_reference_or_prediction(self):
        for size in (0, 2):
            z = np.zeros(size)
            score = compare_surfaces(z, {"A": z}, target=np.zeros(size, bool)).methods["A"]
            self.assertTrue(np.isnan([score.coverage, score.reference_coverage, score.own.mae]).all())
        score = compare_surfaces([np.nan], {"A": [1]}, target=[True]).methods["A"]
        self.assertEqual(score.coverage, 1)
        self.assertTrue(np.isnan(score.reference_coverage))
        score = compare_surfaces([1], {"A": [np.nan]}, target=[True]).methods["A"]
        self.assertEqual((score.coverage, score.reference_coverage), (0, 0))
        self.assertTrue(np.isnan(score.own.mae))

    def test_random_missingness_against_scalar_oracle(self):
        rng = np.random.default_rng(70)
        for _ in range(100):
            ref, a, b = rng.normal(size=(3, 19))
            ref[rng.random(19) < 0.2] = np.nan
            a[rng.random(19) < 0.2] = np.inf
            b[rng.random(19) < 0.2] = -np.inf
            target, q, va, vb = rng.random((4, 19)) < 0.8
            result = compare_surfaces(
                ref, {"A": a, "B": b}, target=target,
                reference_valid=q, valid={"A": va, "B": vb},
            )
            area = {i for i in range(19) if target[i]}
            check = {i for i in area if q[i] and np.isfinite(ref[i])}
            keep_a = {i for i in area if va[i] and np.isfinite(a[i])}
            keep_b = {i for i in area if vb[i] and np.isfinite(b[i])}
            common = check & keep_a & keep_b
            self.assertEqual(result.n_target, len(area))
            self.assertEqual(result.n_reference, len(check))
            self.assertEqual(result.n_common, len(common))
            for name, z, keep in (("A", a, keep_a), ("B", b, keep_b)):
                m = result.methods[name]
                self.assertEqual((m.n_valid, m.own.n), (len(keep), len(keep & check)))
                if area:
                    self.assertEqual(m.coverage, len(keep) / len(area))
                if common:
                    mae = sum(abs(z[i] - ref[i]) for i in common) / len(common)
                    self.assertAlmostEqual(m.common.mae, mae)
                else:
                    self.assertTrue(np.isnan(m.common.mae))

    def test_no_broadcast_or_silent_mask_coercion(self):
        for args in (
            dict(predictions={}), dict(predictions={"A": [[1]]}),
            dict(predictions={"A": np.ma.array([1], mask=[True])}),
            dict(valid={"other": [True]}), dict(valid={"A": [np.nan]}),
            dict(target=[1]), dict(target=[[True]]), dict(reference_valid=[False, True]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                kwargs = dict(reference=[1], predictions={"A": [1]}, target=[True])
                compare_surfaces(**(kwargs | args))


class SlopeTests(unittest.TestCase):
    def test_plane_on_rectangular_grid_and_offset_invariance(self):
        i, j = np.indices((5, 6))
        plane = 3 * j + 8 * i
        target = np.ones(plane.shape, bool)
        kwargs = dict(dx_m=3, dy_m=4, valid=target)
        a = slope_degrees(plane, **kwargs)
        b = slope_degrees(plane - 10, **kwargs)
        np.testing.assert_allclose(a, b, equal_nan=True)
        np.testing.assert_allclose(a[1:-1, 1:-1], np.degrees(np.arctan(np.sqrt(5))))
        self.assertEqual(np.isfinite(a).sum(), 12)

    def test_exclude_edges_holes_and_cross_split_neighbours(self):
        z = np.zeros((5, 5))
        target = np.ones_like(z, bool)
        z[2, 2] = np.nan
        expected = np.zeros_like(target)
        expected[1:4:2, 1:4:2] = True
        s = slope_degrees(z, dx_m=1, dy_m=1, valid=target)
        np.testing.assert_array_equal(np.isfinite(s), expected)
        target[2, 2] = False
        z[2, 2] = 1e8
        b = slope_degrees(z, dx_m=1, dy_m=1, valid=target)
        np.testing.assert_allclose(b, s, equal_nan=True)
        np.testing.assert_array_equal(slope_support(target), expected)
        self.assertFalse(slope_support(np.ones((2, 9), bool)).any())

    def test_invalid_spacing_or_dimensionality(self):
        for dx in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                slope_degrees([[1]], valid=[[True]], dx_m=dx, dy_m=1)
        with self.assertRaises(ValueError):
            slope_degrees([1, 2], valid=[True, True], dx_m=1, dy_m=1)


class CraterTests(unittest.TestCase):
    def setUp(self):
        row, col = np.indices((31, 31))
        self.radius = np.hypot(row - 15, col - 15)
        self.ref = np.where(self.radius <= 2, -4.0, 0.0)
        self.ref[(self.radius >= 9) & (self.radius <= 11)] = 2.0
        self.kw = dict(target=np.ones_like(self.ref, bool), center_rc=(15, 15),
                       radius_m=10, dx_m=1, dy_m=1)

    def test_depth_signed_error_offset_and_outlier(self):
        a = self.ref + 7
        b = self.ref.copy()
        b[self.radius <= 2] += 1
        b[15, 25] = 1e6
        s = compare_crater_depths(self.ref, {"A": a, "B": b}, **self.kw)
        self.assertEqual(s.status, "ok")
        self.assertEqual((s.n_floor_target, s.n_rim_target), (13, 128))
        self.assertEqual(sum(s.rim_sector_counts), s.n_rim_common)
        self.assertEqual(s.reference_depth_m, 6)
        self.assertEqual(s.depths_m, {"A": 6, "B": 5})
        self.assertEqual(s.errors_m, {"A": 0, "B": -1})

    def test_recompute_reference_and_baseline_on_matching_support(self):
        ref = self.ref.copy()
        ref[self.radius <= 2] = np.arange(13)
        b = ref.copy()
        b[13, 15] = np.nan  # omit floor value 0 everywhere, median becomes 6.5
        s = compare_crater_depths(ref, {"A": ref, "B": b}, **self.kw)
        self.assertEqual((s.n_floor_common, s.reference_depth_m), (12, -4.5))
        self.assertEqual(s.errors_m, {"A": 0, "B": 0})

    def test_clipping_low_support_and_missing_sector(self):
        row, col = np.indices(self.ref.shape)
        octant = (col > 15) & (row >= 15) & (row < col)
        for status, changes in (
            ("clipped", dict(center_rc=(5, 15))),
            ("clipped", dict(target=self.radius > 0)),
            ("empty_zone", dict(radius_m=0.3)),
            ("low_coverage", dict(reference_valid=self.radius > 2)),
            ("low_coverage", dict(valid={"A": self.radius < 9})),
            ("sparse", dict(valid={"A": ~octant})),
        ):
            with self.subTest(status=status):
                s = compare_crater_depths(self.ref, {"A": self.ref}, **(self.kw | changes))
                self.assertEqual(s.status, status)
                self.assertTrue(np.isnan([s.reference_depth_m, s.depths_m["A"],
                                          s.errors_m["A"]]).all())

    def test_subpixel_center_metric_spacing_and_no_leak_from_invalid_sample(self):
        row, col = np.indices((41, 81))
        distance = np.hypot((row - 20.5) * 2, col - 40.5)
        z = np.where(distance <= 4, -3.0, 0.0)
        z[(distance >= 18) & (distance <= 22)] = 4.0
        valid = np.ones_like(z, bool)
        valid[20, 40] = False
        a = z.copy()
        a[20, 40] = 1e6
        s = compare_crater_depths(
            z, {"A": a}, target=np.ones_like(valid), valid={"A": valid},
            center_rc=(20.5, 40.5), radius_m=20, dx_m=1, dy_m=2,
        )
        self.assertEqual(s.status, "ok")
        self.assertEqual(s.n_floor_common, np.count_nonzero(distance <= 4) - 1)
        self.assertEqual((s.reference_depth_m, s.errors_m["A"]), (7, 0))

    def test_invalid_geometry(self):
        for change in (dict(radius_m=0), dict(center_rc=(1, np.nan)), dict(floor_fraction=0.9)):
            with self.assertRaises(ValueError):
                compare_crater_depths(self.ref, {"A": self.ref}, **(self.kw | change))


class GroupTests(unittest.TestCase):
    def test_split_overlap_including_validation_and_duplicates(self):
        check_disjoint_groups(fit=["p1", "p1"], validation=["p2"], test=["p3"])
        for roles in (
            (["p1"], ["p1"], ["p2"]), (["p1"], [], ["p1"]), ([], ["p1"], ["p1"]),
            ([], [], []), ([], [], [" "]), ([], [], [1]), ([], [], "orbit"),
        ):
            with self.subTest(roles=roles), self.assertRaises(ValueError):
                check_disjoint_groups(fit=roles[0], validation=roles[1], test=roles[2])

    def test_equal_cluster_weight_finite_pairs_and_repeated_draws(self):
        # Differences in A are 0 and 2, in B are 5. C has no paired result.
        base = [2, 1, 3, np.nan, 1]
        cand = [2, 3, 8, -100, np.inf]
        ids = ["A", "A", "B", "B", "C"]
        s = paired_cluster_bootstrap(base, cand, ids, n_boot=1000, seed=11)
        self.assertEqual((s.n_rows, s.n_pairs, s.n_clusters_total, s.n_clusters), (5, 3, 3, 2))
        self.assertEqual((s.delta, s.low, s.high), (3, 1, 5))
        self.assertEqual(s, paired_cluster_bootstrap(base, cand, ids, n_boot=1000, seed=11))
        # Duplicating the whole of one cluster does not increase its weight.
        duplicate = paired_cluster_bootstrap(
            base + base[:2], cand + cand[:2], ids + ids[:2], n_boot=1000, seed=11
        )
        self.assertEqual((duplicate.delta, duplicate.low, duplicate.high), (3, 1, 5))

    def test_resample_clusters_not_pixels_and_keep_pairs(self):
        base = np.array([10, 101, 13, 19, 4, 900])
        cand = base + [-3, 1, 7, -5, -3, 0]
        ids = [0, 0, 1, 2, 2, 3]
        s = paired_cluster_bootstrap(base, cand, ids, seed=41, n_boot=400, confidence=0.8)
        rng = np.random.default_rng(41)
        expected = np.array([-1, 7, -4, 0])[rng.integers(4, size=(400, 4))].mean(axis=1)
        self.assertEqual(s.delta, 0.5)
        np.testing.assert_allclose([s.low, s.high], np.quantile(expected, [0.1, 0.9]))

    def test_zero_one_and_constant_clusters(self):
        for args in (([], [], []), ([np.nan], [1], [0])):
            s = paired_cluster_bootstrap(*args)
            self.assertEqual((s.n_pairs, s.n_clusters), (0, 0))
            self.assertTrue(np.isnan([s.delta, s.low, s.high]).all())
        s = paired_cluster_bootstrap([2, 5], [1, 2], [7, 7])
        self.assertEqual((s.n_clusters, s.delta), (1, -2))
        self.assertTrue(np.isnan([s.low, s.high]).all())
        s = paired_cluster_bootstrap([2, 5], [1, 4], [7, 8])
        self.assertEqual((s.delta, s.low, s.high), (-1, -1, -1))

    def test_reject_bad_group_labels_or_bootstrap_parameters(self):
        for ids in ([1, np.nan], ["a", ""], [1, "1"], [True, False],
                    [1], [[1, 2]], [None, 1], np.array(["track", "nan"])):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                paired_cluster_bootstrap([1, 2], [1, 3], ids)
        for kwargs in (dict(confidence=1), dict(confidence=np.nan),
                       dict(n_boot=0), dict(n_boot=2.5)):
            with self.assertRaises(ValueError):
                paired_cluster_bootstrap([1, 2], [1, 3], [1, 2], **kwargs)


if __name__ == "__main__":
    unittest.main()
