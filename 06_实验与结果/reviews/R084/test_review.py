"""R084 synthetic tests only. No git or receipt access."""
import sys
from pathlib import Path
import unittest
from xml.etree.ElementTree import fromstring

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review as r
import numpy as np


class Review(unittest.TestCase):
    def test_one_sided_missing(self):
        x = np.array([1., 1., 2., np.nan])
        y = np.array([False, True, True, False])
        self.assertEqual(r.auc(x, y), .75)
        self.assertEqual(r.auc(x, y, np.array([1, 1, 2, 2])), .5)
        self.assertIsNone(r.auc(x, ~np.isfinite(x)))
        self.assertEqual(r.summary(x.reshape(2, 2))["missing"], 1)

    def test_edges(self):
        edges = [("0/1/1", "0/1/2", 7), ("0/1/2", "0/1/3", 11)]
        s = [dict(key=f"0/1/{k}", **{d: dict(disc_full=(d == "fixed" or k <= 2))
                                     for d in r.DOMAINS}) for k in (1, 2, 3)]
        data = dict(spots=s, same_edges=[dict(key_a=a, key_b=b, inv_weight=n) for a, b, n in edges],
                    binding=dict(position=dict(point_keys=[p["key"] for p in s])))
        n, w = r.eligibility(data, edges)
        self.assertEqual((n["fixed"], n["common6"]), (2, 1))
        self.assertEqual(w["all"]-w["common6"], r.Fraction(1, 11))
        s[0]["common6"]["disc_full"] = False
        self.assertRaises(ValueError, r.eligibility, data, edges)

    def test_midrank_and_split(self):
        x = np.array([1., 1., np.nan, 2., -99., 1.e9])
        train = np.arange(4)
        a = r.midrank(x, train)
        self.assertTrue(np.allclose(a[:, 0], [1/3, 1/3, .5, 5/6, 0., 1.]))
        self.assertTrue(np.array_equal(a[:, 1], [0, 0, 1, 0, 0, 0]))
        y = np.zeros(20, dtype=bool)
        y[-5:] = True
        p = r.predict(np.arange(15), np.arange(15, 20), y, np.zeros((20, 1)))
        self.assertTrue(np.all(p == 1/17))

    def test_prior_boundaries_and_adjacency(self):
        x = dict(height_m=0., bias_px=-2.)
        b = dict(height_m=20., bias_px=-1.)
        self.assertTrue(r.near(x, b))
        self.assertFalse(r.near(x, dict(b, height_m=20.001)))
        self.assertFalse(r.near(x, dict(b, bias_px=-.999)))
        self.assertFalse(r.near(x, {}))
        z = np.array([[1, 0, 1, 1], [1, 1, 1, 0]], dtype=bool)
        self.assertEqual(r.adjacency(z), 3)
        self.assertEqual(r.longest(z[0]), 2)
        self.assertEqual(r.null_counts(2, [1, 1, 2])["reference_ge"], 1)

    def test_map(self):
        rows = [dict(status="weak", reject=True)]*4
        xy = np.array([[1300., m] for m in (-13000, -4600, 5600, 14000)])
        pic = fromstring(r.map_svg(rows, xy, np.arange(1, 5)))
        self.assertEqual(len(pic.findall(".//{*}circle")), 6)  # 4 data and two legend entries


if __name__ == "__main__":
    unittest.main(verbosity=2)
