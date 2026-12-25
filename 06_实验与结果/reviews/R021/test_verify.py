"""Small negative controls and invariants. No solver, raw archive or new terrain."""
import json
import math
import unittest
from unittest.mock import patch

from verify import (CELLS, HERE, REPORT, byte_id, comparison, contrast, dependence,
                    distance, match_stats, measure, np, quantiles, read_bundle,
                    right_tail)
from optics import INDEX, SLOTS


def measurements():
    ring, bottom = [np.zeros((64, 64), bool) for _ in range(2)]
    ring[20, 20:22] = True
    bottom[30, 30:32] = True
    return ring, bottom


class Check(unittest.TestCase):
    def test_array_identity_includes_shape_precision_and_content(self):
        x = np.arange(32, dtype="<f4").reshape(4, 8)
        y = x.copy()
        y[0, 0] = np.nextafter(np.float32(0), np.float32(1))
        self.assertEqual(len({byte_id(a) for a in (x, x.T, x.ravel(), x.astype("<f8"), y)}), 5)
        self.assertEqual(byte_id(x), byte_id(np.array(x, order="F")))

    def test_bad_archive_member_and_duplicate_rejected(self):
        from verify import METHODS, GAUSS
        names = {"alpha0", "init_m", "init_mean_m", "fitted", "weight", "information"}
        names |= set(METHODS) | {p+m for p in ("opacity_", "centers_") for m in GAUSS}
        info = dict(key="k", hashes=dict.fromkeys(names, "fake"), images="fake", signature="sig")
        for f in (["images", "meta", "times"], [*names, "images", "meta", "times", "images"]):
            with patch("verify.np.load") as load:
                load.return_value.__enter__.return_value.files = f
                with self.assertRaisesRegex(ValueError, "duplicate member"):
                    read_bundle(HERE/"k.npz", info, "sig", {})

    def test_distances_and_common_shift(self):
        self.assertEqual(distance([-1., 2., .5]), (3., (1., 2., .5, 3., 1.5, 1.5)))
        self.assertEqual(distance([.5]*3)[0], .5)
        z = np.zeros((64, 64))
        z[20, 20:22], z[30, 30:32] = [1., 2.], [-1., 0.]
        self.assertEqual(contrast(z, measurements()), 2.)
        self.assertEqual(contrast(z+1, measurements()), 2.)

    def test_closed_endpoints_one_ulp_and_invalid_support(self):
        z = np.zeros((64, 64), dtype=np.float32)
        y = z.astype(float)
        z[8, 8], z[55, 55], z[7, 30] = 3, -3, np.nan
        self.assertEqual(measure(z, y, measurements())[:2], (2304, 2))
        z[55, 55] = np.nextafter(np.float32(-3), np.float32(-4))
        self.assertEqual(measure(z, y, measurements())[:4], (2303, 1, None, None))
        z[55, 55] = np.nan
        self.assertEqual(measure(z, y, measurements())[0], 2303)
        y[9, 9] = 2.949999995
        self.assertEqual(measure(y, y, measurements())[1:], (1, 0., 0., 0))

    def test_slot_and_ledger_identity(self):
        self.assertEqual(set(INDEX.keys()), set(SLOTS))
        self.assertEqual(INDEX[12, "fixed", "P"], 0)
        self.assertEqual(INDEX[12, "fixed", "F"], 11)
        self.assertEqual(INDEX[8, "changed", "M"], 2)
        data = json.loads((HERE/"images.json").read_bytes())
        self.assertEqual(data["slot_order"], [list(k) for k in sorted(INDEX, key=INDEX.get)])

    def test_aggregate_change_is_not_the_joint_gate(self):
        table = {}
        for c in CELLS:
            table[1, c, "robust"] = distance([1., 0., 0.])
            table[1, c, "curvature"] = distance([0., .5, 0.])
        b = comparison(table, 1, "robust")
        self.assertTrue(b["gain"] and b["cell"])
        self.assertFalse(b["protected"] or b["win"])
        table[1, CELLS[0], "curvature"] = None, None
        self.assertEqual(comparison(table, 1, "robust"),
                         dict(complete=False, win=False, capped=-2.5/8))

    def test_binomial_order_when_doubles_tie(self):
        self.assertGreater(right_tail(11), right_tail(17))
        self.assertEqual(right_tail(11)/2**128, right_tail(17)/2**128)
        self.assertEqual(right_tail(128), 1)
        for k, multiplier in zip((78, 77, 76, 74), (4, 3, 2, 1)):
            self.assertLessEqual(20*multiplier*right_tail(k), 2**128)
            self.assertGreater(20*multiplier*right_tail(k-1), 2**128)

    def test_correlation_overcounts_if_duplicated(self):
        x = dependence([[a]*8 for a in range(16)])
        self.assertAlmostEqual(x["se_ratio"], math.sqrt(8))
        self.assertAlmostEqual(x["avg_r"], 1.)

    def test_percentiles_and_strict_comparison(self):
        self.assertAlmostEqual(quantiles([3., 0., 1., 2.])["p90"], 2.7)
        with self.assertRaises(ValueError):
            match_stats({"p": 1.e-17}, {"p": 0.})
        with self.assertRaises(ValueError):
            match_stats({"wins": 3}, {"wins": 4})

    def test_report_consistency(self):
        r = json.loads((HERE/"validation.json").read_bytes())
        self.assertEqual(r["R013_sha256"], REPORT)
        self.assertEqual(r["archive"]["array_count"], 256*27)
        self.assertEqual(r["archive"]["recomputed_csv"], r["files"]["trials.csv"])
        self.assertEqual(r["archive"]["text_diffs"], {})
        for name, family in r["full_comparisons"].items():
            diag = r["diagnostics"][name]
            self.assertEqual(sum(diag["missed_gates"].values()), family["complete"])
            self.assertEqual(diag["missed_gates"]["win"], family["wins"])
            self.assertLessEqual(diag["if_boundary_win_total"], family["wins"]+4)
            self.assertLess(diag["if_boundary_win_total"], 74)


if __name__ == "__main__":
    unittest.main()
