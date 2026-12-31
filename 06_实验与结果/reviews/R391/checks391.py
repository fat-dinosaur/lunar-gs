"""Small falsification cases. No real inputs, network client or references."""
from pathlib import Path
import struct
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit391 import np, FB, F, BM, DELTA, copy_d, reconstruct, view_z
from judge391 import summary, transition, decision, x4, make_tables
from single391 import parse, bounded


class Artificial(unittest.TestCase):
    def test_endian_bottom_first_and_origin(self):
        rows = [[-2., -1., 0., 1.], [5., 6., 7., 8.], [10., np.inf, 12., 13.]]
        for sign, endian in (("-", "<"), ("", ">")):
            blob = ("Pf\r\n4 3\r\n"+sign+"2.0\r\n").encode() + b"".join(
                struct.pack(endian+"4f", *v) for v in rows[::-1])
            d, meta = parse(blob, size=(4, 3), crop=(1, 0, 3, 3))
            np.testing.assert_equal(d, [[-1, 0], [6, 7], [np.nan, 12]])
            self.assertEqual(meta["plus_inf"], 1)
            for bad in (blob.replace(b"4 3", b"3 4"), blob[:-1], blob+b"X",
                        blob.replace(b"Pf", b"PF"), blob.replace(b"2.0", b"0.0")):
                with self.assertRaises(ValueError):
                    parse(bad, size=(4, 3), crop=(1, 0, 3, 3))

    def test_bad_codes(self):
        for invalid in (-np.inf, np.nan, -210., np.inf):
            with self.assertRaises(ValueError):
                parse(b"Pf\n1 1\n-1\n"+struct.pack("<f", invalid), size=(1, 1), crop=(0, 0, 1, 1))

    def test_twice_offset_and_metre(self):
        d = -9.059
        left, x = 1450., (1450.-1445.077)*BM/200
        z = F*BM/200
        right = 1654.136+F*(x-BM)/z
        self.assertAlmostEqual(left-right, d)
        self.assertAlmostEqual(1000*z, FB/(d+DELTA))
        self.assertGreater(abs(FB/(d+2*DELTA)-1000*z), 1000)
        self.assertGreater(abs(z-1000*z), 1000)
        self.assertLess(FB/d, 0)

    def test_exact_pixel_boundary(self):
        dp = np.array([22.1875, 24.625])
        d = dp-[1., 2.]
        z, truth = FB/(dp+DELTA), FB/(d+DELTA)
        self.assertGreater(FB/z[0]-DELTA-d[0], 1.)
        row = summary(z, truth, np.ones(2, bool), d, dp)
        self.assertEqual((row["ok_px1"], row["ok_px2"]), (1, 2))

    def test_transparency(self):
        a = np.array([1e-6, np.nextafter(1e-6, 1.), .499, .5, .8])
        z = np.array([0., 3., 4., 1., 5.])
        np.testing.assert_equal(view_z(a, z, "half"), [np.nan, np.nan, np.nan, 1000., 5000.])
        np.testing.assert_equal(view_z(a, z, "native"), [np.nan, 3000., 4000., 1000., 5000.])
        with self.assertRaises(ValueError):
            view_z(np.array([1.]), np.array([0.]), "half")

    def test_donor_not_recursive(self):
        n = np.nan
        d = np.array([[9, n, n, n, 1], [n]*5, [2, n, 2, n, n]])
        source, interp, r2 = reconstruct(d)
        self.assertEqual(source["row"][0, 1], 4)
        self.assertEqual(source["row"][2, 1], 10)
        self.assertEqual(source["nearest"][0, 1], 0)
        self.assertEqual(source["nearest"][0, 3], 4)
        np.testing.assert_array_equal(source["row"][1], source["nearest"][1])
        np.testing.assert_equal(interp[0], [9., 7., 5., 3., 1.])
        np.testing.assert_equal(np.sort(copy_d(d, source["swap"])[source["swap"] >= 0]), [1, 2, 2, 9])
        self.assertEqual(r2[2, 4], 4)
        # Equidistant endpoints compete for one donor. Move it once to the first.
        self.assertEqual(reconstruct(np.array([[n, 4., n]]))[0]["swap"].tolist(), [[1, -1, -1]])
        with self.assertRaises(ValueError):
            copy_d(d, np.ones(d.shape, int))

    def test_missing_is_not_zero_or_free(self):
        truth = np.array([100., 100., 100., np.nan, 100.])
        x = np.array([90., 100., 98., 200., 230.])
        y = np.array([100., np.nan, np.nan, 100., 110.])
        mask = np.ones(x.shape, bool)
        r = summary(y, truth, mask)
        self.assertEqual((r["N"], r["no_ref"], r["both"], r["lost"], r["ok10"]), (5, 1, 2, 2, 2))
        self.assertEqual(r["cap100"], 52.5)
        t = transition(x, y, truth, mask)
        self.assertEqual((t["net"], t["flips"], t["lost_good"], t["gain"]), (-1, 3, 2, 1))
        self.assertLess(t["common_mae_b"], t["common_mae_a"])
        self.assertGreater(r["cap100"], summary(x, truth, mask)["cap100"])
        self.assertIsNone(summary(y, truth, ~mask)["cap100"])

    def test_flat_reverse_or_absent(self):
        truth = np.tile([3000., 0, 0, 0, 3020.], (3, 1))
        y = truth.copy()
        y[:, -1] = [3000., 2980., np.nan]
        t = summary(x4(y), x4(truth), np.ones((3, 1), bool))
        self.assertEqual((t["relief_gt10"], t["flat_reverse"], t["relief_missing"]), (3, 2, 1))
        self.assertAlmostEqual(t["cap100"], 160/3)

    def test_not_best_restart(self):
        pts, edges = {}, {}
        for k in ("nearest", "row", "linear", "repeat0", "nearest0", "row0",
                  "nearest60", "row60", "repeat60"):
            for g in ("H", "O", "all", "OO", "contrast"):
                pts[k, g] = edges[k, g] = dict(ok10=10, cap100=70., ref=100)
        for k, v in (("nearest60", 16), ("repeat60", 13), ("row60", 15)):
            pts[k, "H"]["ok10"] = v
        outcome = decision(pts, edges)
        self.assertEqual(outcome["drift_abs"], 3)
        self.assertFalse(outcome["both_nearest_runs"])

    def test_all_arms_and_partitions(self):
        d = np.arange(16.).reshape(2, 8)
        d[0, 0] = np.nan
        yy, xx = np.indices(d.shape)
        old = (xx < 3) | (yy == 1)
        layers = dict(old=old, high=~old, near=xx <= 6, same=xx < 5, contrast=~old[:, 4:])
        orig = np.where(old, d+1., np.nan)
        direct = dict.fromkeys(("nearest", "row", "linear"), d)
        direct.update(sparse=orig, swap=orig)
        z = {k: FB/(v+DELTA) for k, v in direct.items()}
        for method in ("nearest", "repeat", "row", "sparse", "swap"):
            z[method+"0"] = z["sparse"]
            z[method+"60"] = z["linear"]
        rows, decision = make_tables(d, {"half": z, "native": z}, layers, direct)
        self.assertEqual(decision["reference"]["known"], 15)
        self.assertEqual(len(rows["points"]), 2*15*8)
        self.assertEqual(len(rows["edges"]), 2*15*5)
        self.assertFalse(decision["half"]["all_three"])

    def test_transport_failures(self):
        class Response:
            headers = {}
            status_code = 302
        for code, headers in [(302, {}), (200, {"Content-Encoding": "gzip"}),
                              (200, {"Content-Length": "30000000"})]:
            r = Response()
            r.status_code, r.headers = code, headers
            with self.assertRaises(ValueError):
                bounded(r, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
