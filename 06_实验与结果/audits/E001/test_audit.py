"""Small CPU-only synthetic checks. No main-worktree files, no training."""

import unittest

import numpy as np

from audit_e001 import cluster_stats, common_contrast, costs
from rebuild import GS, Key, assess, depth, gate, slope, sweep_crop, verify_row


class Pairing(unittest.TestCase):
    def test_equal_weight_over_textures_not_rows(self):
        r = cluster_stats([(1, 4, 1., 0.), (1, 8, 2., 1.), (2, 4, 0., 2.),
                           (2, 8, None, 1.), (3, 4, 1., None)])
        self.assertEqual((r["n_pairs"], r["n_textures"]), (3, 2))
        self.assertEqual((r["delta_m"], r["pair_weighted_m"]), (0.5, 0))
        self.assertEqual((r["low_m"], r["high_m"]), (-1, 2))
        self.assertEqual((r["loo_min_m"], r["loo_max_m"]), (-1, 2))

    def test_reject_duplicate_as_extra_initialization(self):
        with self.assertRaises(ValueError):
            cluster_stats([(3, 4, 1., 2.), (3, 4, None, None)])

    def test_no_pairs_and_single_texture(self):
        self.assertEqual(cluster_stats([(1, 4, None, None)]), dict(n_pairs=0, n_textures=0))
        r = cluster_stats([(1, 8, 2., 0.)])
        self.assertEqual((r["delta_m"], r["low_m"], r["high_m"]), (-2, None, None))

    def test_missing_row_cannot_be_replaced_by_zero(self):
        for observed in ("0", "nan"):
            with self.assertRaises(ValueError):
                verify_row({"depth_m": None}, {"depth_m": observed}, "toy", {})
        with self.assertRaises(ValueError):
            verify_row({"depth_m": 1.}, {"depth_m": "0.9"}, "toy", {})


class Domains(unittest.TestCase):
    def setUp(self):
        i, j = np.indices((11, 11))
        floor = (i >= 4) & (i < 6) & (j >= 4) & (j < 6)
        rim = (np.maximum(abs(i-5), abs(j-5)) == 4)
        sector = (np.degrees(np.arctan2(i-5, j-5)) % 360 // 45).astype(int)
        self.zones = (floor, rim, sector)
        self.truth = np.where(floor, -1., 0.)
        self.cfg = dict(margin_px=1, require_region_fraction=0.75, opacity_threshold=0.5,
                        gsd_m=1., stereo={"max_abs_m": 3})
        self.key = Key(4, "wide", 4, "P", 11)

    def case(self, holes):
        opacity = np.ones((13, 13))
        for i, j in holes:
            opacity[i+1, j+1] = 0.49
        arrays = {m+"_m": np.pad(self.truth, 1) for m in GS}
        arrays.update(opacity=opacity, fitted=opacity[None], images=np.zeros((1, 13, 13)))
        return assess(self.cfg, self.key, arrays, self.truth.copy(), (self.truth, *self.zones))

    def test_exact_75_percent_and_strict_counts(self):
        mask = np.ones_like(self.truth, bool)
        self.assertEqual(gate(self.zones, mask, 0.75)[:2], (True, "sparse"))
        mask[4, 4] = False
        self.assertEqual(gate(self.zones, mask, 0.75)[:2], (True, "low_coverage"))
        self.assertEqual(depth(self.truth + 5, self.zones, mask), 1)
        mask[4, 5] = False
        self.assertFalse(gate(self.zones, mask, 0.75)[0])

    def test_shared_mask_can_hide_a_complete_baseline(self):
        v = self.case([(4, 4), (4, 5)])
        self.assertIsNone(v["rows"]["sweep"]["depth_m"])
        self.assertEqual(v["rows"]["sweep"]["coverage"], 1.)
        self.assertEqual(v["own"]["sweep"], 1.)
        self.assertIsNone(v["own"]["mean"])

    def test_equal_penalty_and_independent_baseline(self):
        v = self.case([(4, 4), (4, 5)])
        r = costs({self.key: v}, self.cfg)[1]
        self.assertEqual((r["mean_cost_m"], r["delta_m"], r["sweep_cost_m"]), (1., 0., 0.))

    def test_view_intersection_is_not_intersection_of_case_ids_only(self):
        a, b = self.case([(4, 4)]), self.case([(4, 5)])
        self.assertEqual(a["rows"]["mean"]["measured"], 1)
        self.assertEqual(b["rows"]["mean"]["measured"], 1)
        self.assertEqual(common_contrast([a, b], 0.75), [(None, None), (None, None)])

    def test_slope_never_reads_a_masked_neighbour(self):
        i, _ = np.indices((7, 7))
        z = i.astype(float)
        z[3, 3] = 999
        values = slope(z, z < 100, 1.)
        self.assertEqual(len(values), 20)
        np.testing.assert_allclose(values, 45.)

    def test_constant_stereo_has_no_unique_winner(self):
        cfg = dict(n=16, margin_px=4, gsd_m=1., stereo=dict(window=3, increment_m=1, max_abs_m=1))
        z = sweep_crop(cfg, np.ones((2, 16, 16))*0.25, [-5, 5])
        self.assertTrue(np.isnan(z).all())


if __name__ == "__main__":
    unittest.main()
