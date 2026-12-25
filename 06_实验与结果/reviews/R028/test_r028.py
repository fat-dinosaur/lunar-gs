"""无参考单测。人工曲面、坏签与结果表代数，不读取真实观测。"""
import csv
import io
import math
import unittest

import numpy as np

from analyze import by_pass, linked
from disk import disk, E, S, XY
from sealed import HERE, OTHERS, TRACKS, encoded, sha, verified_maps


def read(name):
    with (HERE/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def analytic(t, r):
    # 旋转后令直线为 x=t。求右弓形的面积、一阶矩和均匀盘上的 |x-t|。
    if abs(t) >= r:
        return abs(t)
    h = math.sqrt(r*r-t*t)
    area = r*r*math.acos(t/r)-t*h
    return t+2*(2*h**3/3-t*area)/(math.pi*r*r)


class Audit(unittest.TestCase):
    def test_weights(self):
        d = disk()
        self.assertEqual((len(d.idx), len(d.nodes), int(d.inside.sum())), (678, 375, 317))
        self.assertAlmostEqual(d.kernel.sum(), 1., places=13)
        self.assertTrue(np.all(d.kernel >= 0.))
        np.testing.assert_allclose(d.kernel@XY, [0., 0.], atol=1e-12)
        self.assertAlmostEqual(d.signed(E+S), 0., places=12)
        self.assertAlmostEqual(d.signed(E*0+3), 3., places=12)

    def test_circle_clipping(self):
        for diameter in (30, 40, 50):
            k = disk(diameter)
            for theta in (0., .47, math.pi/4, 2.4):
                for frac in (-1.1, -.9999, -.8, -.123, 0., .25, .86, .99999, 1.1):
                    t = frac*k.radius
                    z = E*math.cos(theta)+S*math.sin(theta)-t
                    signed, lo, avg, hi = k.absolute(z)
                    self.assertAlmostEqual(signed, -t, places=11)
                    self.assertAlmostEqual(avg, analytic(t, k.radius), places=10)
                    self.assertLessEqual(abs(signed), lo)
                    self.assertLessEqual(lo, avg)
                    self.assertLessEqual(avg, hi)

    def test_folded_surface(self):
        for t in (0., .03, 5.1, 13.45, 19.9, 25.):
            z = abs(E)-t
            expected = 4*disk().radius/(3*math.pi)-t+2*(analytic(t, disk().radius)-4*disk().radius/(3*math.pi))
            self.assertAlmostEqual(disk().absolute(z)[2], expected, places=10)
            a, *rest = disk().absolute(z)
            b, *other = disk().absolute(-z)
            self.assertAlmostEqual(a, -b)
            np.testing.assert_allclose(other, rest, atol=1e-11)

    def test_missing_and_zero(self):
        self.assertEqual(disk().absolute(0.*E), (0., 0., 0., 0.))
        z = E.copy()
        z[0, 0] = np.nan
        self.assertAlmostEqual(disk().signed(z), 0.)
        z[48, 48] = np.nan
        with self.assertRaises(ValueError):
            disk().absolute(z)

    def test_array_signature(self):
        z = E.copy()
        buf = io.BytesIO()
        np.savez(buf, case=z)
        identity = sha(encoded([z.dtype.str, list(z.shape)])+z.tobytes())
        np.testing.assert_array_equal(verified_maps(buf.getvalue(), {"case": identity})["case"], z)
        with self.assertRaises(ValueError):
            verified_maps(buf.getvalue(), {"case": "a"*64})
        with self.assertRaises(ValueError):
            verified_maps(buf.getvalue(), {})

    def test_address_and_clusters(self):
        a = dict(date="x", row="12", utc="2000-01-01T00:00:01", lon_E="0", lat_N="0")
        b = dict(a, row="13", utc="2000-01-01T00:00:02", lat_N=".05")
        self.assertTrue(linked(a, b))
        for kw in (dict(date="y"), dict(row="14"), dict(lat_N=".01"), dict(utc="2000-01-01T00:00:03")):
            self.assertFalse(linked(a, dict(b, **kw)))
        rows = [dict(date=d, value=x) for d, x in zip("aab", (1., 3., 10.))]
        self.assertEqual(by_pass(rows, "ab", lambda r: r["value"]), 6.)
        self.assertIsNone(by_pass(rows, "abc", lambda r: r["value"]))

    def test_sharpness_and_lattice(self):
        # 合成整数标尺，允许每个位置任选同一参照，两端均可到达。
        g = np.array([1.04, 3.24, -4., .1])
        b = np.array([1.06, -1.5, -4., -.1])
        w = np.array([.05, .35, .1, .50])
        d = g-b
        cap = w@abs(d)
        for sign in (1., -1.):
            t = np.where(sign*d >= 0, np.ceil(np.maximum(g, b)), np.floor(np.minimum(g, b)))
            self.assertAlmostEqual(w@(abs(b-t)-abs(g-t)), sign*cap)
        for t in np.linspace(-8, 8, 100):
            diff = abs(b-t)-abs(g-t)
            factor = np.clip((2*t-g-b)/np.where(d != 0, abs(d), 1.), -1., 1.)
            np.testing.assert_allclose(diff, d*factor, atol=1.e-13)
            self.assertLessEqual(abs(w@diff), cap+1.e-13)

    def test_join_and_bounds(self):
        sites = read("sites")
        data = read("contrasts")
        self.assertEqual([s["key"] for s in sites], [f"{i:03d}" for i in range(1, 155)])
        keys = {s["key"] for s in sites if s["nominal40"] == "1"}
        self.assertEqual(len(data), len(keys)*5)
        self.assertEqual({(r["key"], r["other"]) for r in data}, {(k, m) for k in keys for m in OTHERS})
        for row in data:
            a = float(row["mean_abs_m"])
            p, n = float(row["positive_m"]), float(row["negative_m"])
            self.assertTrue(0 <= float(row["lo_m"]) <= a <= float(row["hi_m"]))
            self.assertAlmostEqual(p+n, a)
            self.assertAlmostEqual(p-n, float(row["p1_signed_m"]))
            self.assertAlmostEqual(2*min(p, n), float(row["cancel_m"]))
            self.assertAlmostEqual(abs(float(row["d40_m"])), float(row["cap_m"]))
            self.assertLess(abs(p-n-float(row["d40_m"])), 1.e-8)
        for summary in read("summary"):
            if summary["population"] == "equal3":
                layer = summary["layer"]
                same = [r for r in data if r["other"] == summary["other"]]
                self.assertEqual(sum(int(r[layer]) for r in same), int(summary["n"]))
                for date in TRACKS:
                    self.assertAlmostEqual(sum(float(r["w_"+layer]) for r in same if r["date"] == date), 1/3)
                cap = math.fsum(float(r["w_"+layer])*float(r["cap_m"]) for r in same)
                self.assertAlmostEqual(cap, float(summary["cap_m"]), places=12)
                self.assertLessEqual(cap, float(summary["any_subset_cap_m"])+1.e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
