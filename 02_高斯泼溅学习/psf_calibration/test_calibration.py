"""Checks for the E018 calibration certificate, independent of official data."""
import csv
from fractions import Fraction as F
from itertools import combinations
import json
import math
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import experiment as ex
from experiment import cal, np
from psf_calibration import _witness as w

HERE = Path(__file__).resolve().parent


def vertices(planes):
    """Tiny independent feasibility oracle: enumerate line intersections."""
    for (a, b, c), (u, v, h) in combinations(planes, 2):
        det = a*v-b*u
        if det:
            p, q = F(b*h-c*v, det), F(c*u-a*h, det)
            if all(i*p+j*q+k <= 0 for i, j, k in planes):
                yield p, q


def response(x, variance):
    s = math.sqrt(float(variance))
    return ex.cdf((x.ravel()+.5)/s).reshape(x.shape)-ex.cdf((x.ravel()-.5)/s).reshape(x.shape)


class Checks(TestCase):
    def test_gaussian_tables(self):
        pts, weights = np.polynomial.legendre.leggauss(24)
        r = np.arange(-10*w.Q, 10*w.Q+1)
        for var in (F(".49"), F(".5329"), F(".5629"), F(".5929"), F(".7225")):
            s = math.sqrt(float(var))
            u = (r[:, None]/w.Q+.5*pts)/s
            g = ex.phi(u)/s
            for tab, src in zip(w._sample(var, r), (g, -u*g/s)):
                self.assertLess(np.max(abs(tab/w.S - (src*(weights/2)).sum(axis=1))), 2/w.S)

    def test_radius_reflection_and_contraction(self):
        # Independently integrate the absolute kernel on a much finer grid.
        base = F(".5329")
        b, a, _, budget = w.tables(9, base, F(0), F(".03"))
        weights = [0, 5, 11, 20, 34]
        q, wt = np.polynomial.legendre.leggauss(5)
        u = (np.arange(-9*w.Q, 18*w.Q)[:, None]+.5+q*.5).ravel()/w.Q
        wt = np.tile(wt/(2*w.Q), 27*w.Q)
        x = np.arange(9)[:, None]-u
        for k, j in ((0, 3), (1, 0), (1, 25), (2, 32)):
            masses = []
            for change in (F(0), F(".042")):
                sharp = base+change
                blur = sharp+F(".03")*k
                r = np.einsum("ik,kj->ij", b[weights]/w.P,
                              response(x+j/w.Q-.5, blur))
                r -= np.einsum("ik,kj->ij", a[k, j, weights]/w.P, response(x, sharp))
                masses.append((abs(r)*wt/2).sum(axis=1))
                self.assertTrue(np.all(masses[-1] <= budget[k, j, weights]/w.E))
            self.assertTrue(np.all(masses[1] <= masses[0]+1e-8))

    def test_polygon_against_vertices(self):
        box = [(-1, 0, 0), (1, 0, -1), (0, -1, 0), (0, 1, -1)]
        for seed in range(17):
            poly = [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
            planes = list(box)
            for i in range(1, 8):
                p = ((seed*23+i*13) % 29-14, (seed*37-i*7) % 25-12, (seed+i*5) % 11-5)
                planes.append(p)
                if poly:
                    poly = cal._clip(poly, *p)
                self.assertEqual({(F(x, d), F(y, d)) for x, y, d in poly},
                                 set(vertices(planes)))
        # A tangent may collapse the box to a point. The point must survive.
        p = cal._clip([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], 1, 1, 0)
        self.assertEqual(p, [(0, 0, 1)])

    def test_exclusion_replay(self):
        args = ex.pair("mid", 4, .375, .001, "diagonal")
        replays = cal.audit(*args, 0)
        self.assertEqual(len(replays), 4)
        for rec in replays:
            self.assertFalse(rec["kept"])
            planes = [(-1, 0, 0), (1, 0, -1),
                      (0, -cal.D, (cal.D*49)//51), (0, cal.D, -((cal.D*51+48)//49))]
            planes.extend((a, b, c) for i, u, a, b, c in rec["cuts"])
            self.assertEqual(list(vertices(planes)), [])
        self.assertTrue(any(p["kept"] for p in cal.audit(*args, .375)))

    def test_continuous_calibration_interior(self):
        # Off-grid shifts, independent noise, all gain/offset signs, shared blur.
        for m in (4, 8):
            i = np.arange(-m, m+1)
            for n, name in enumerate(ex.SCENES):
                for j, d in enumerate((-.5, -.413, -.0000003, 0., .27281, .49999999)):
                    s = .73+.04*((j+2*n) % 7)/6
                    t = s if j == 2 else .73+.04*((3*j+n) % 11)/10
                    g = .98+.04*(n % 3)/2
                    h = 1.02-.04*(j % 4)/3
                    c, b = .01*(-1)**j, .01*(-1)**n
                    y = g*ex.scene(name, i, s)+c+.003*np.cos(i*3+n)
                    z = h*ex.scene(name, i+d, t)+b+.003*np.sin(i*7+j)
                    eps = .003000000002
                    lo, hi = cal.interval(y, z, eps)
                    self.assertTrue(lo <= d <= hi, (name, m, d, lo, hi))
                    self.assertEqual((-hi, -lo), cal.interval(z, y, eps))
                    sign = 1 if s <= t else -1
                    self.assertTrue(any(p["order"] == sign and p["kept"] for p in
                                        cal.audit(y, z, eps, d)))

    def test_distinct_boxes_and_unclipped(self):
        a = cal.Frame((.70, .72), (1.1, 1.2), (.06, .2))
        b = cal.Frame((.79, .85), (.8, .93), (-.2, -.05))
        i = np.arange(-4, 5)
        for d in (-.49, .11373):
            y = 1.17*ex.scene("edge", i, .712)+.18
            z = .82*ex.scene("edge", i+d, .825)-.16
            self.assertTrue(y.max() > 1 and z.min() < 0)
            lo, hi = cal.interval(y, z, 1e-11, a, b)
            self.assertTrue(lo <= d <= hi)
            self.assertEqual(cal.interval(z, y, 1e-11, b, a), (-hi, -lo))
            traces = cal.audit(y, z, 1e-11, d, a, b)
            self.assertTrue(all(r["order"] == 1 for r in traces))
            self.assertTrue(any(r["kept"] for r in traces))

    def test_bias_and_gain_obstructions(self):
        i = np.arange(-4, 5)
        fixed = cal.Frame((.75, .75), (1, 1))
        y, z = .51+.04*i, .50+.04*i
        lo, hi = cal.interval(y, z, 1e-8, fixed, fixed)
        self.assertTrue(lo <= -.25 and hi >= .25)
        self.assertLess(ex.previous.interval(y, z, 1e-8)[1], 0)
        g = cal.Frame((.75, .75), offset=(0, 0))
        amp = .46*math.exp((.75*.05)**2/2)*math.sinh(.025)/.025
        y = amp*np.exp(.05*i)
        lo, hi = cal.interval(y, y, 1e-8, g, g)
        self.assertTrue(lo <= -.25 and hi >= .25)

    def test_sigma_only_obstruction(self):
        h = lambda s: math.exp(-.5*(math.pi*s)**2)*2/math.pi
        phi = math.atan((h(.73)-h(.77))/(h(.73)+h(.77)))
        a = lambda x, s: .5+.48*h(s)*np.cos(math.pi*x+phi)
        i = np.arange(-8, 9)
        y, z = a(i, .75), a(i+.25, .73)
        self.assertLess(np.max(abs(z-a(i-.25, .77))), 2e-16)
        unknown = cal.Frame(gain=(1, 1), offset=(0, 0))
        l, r = cal.interval(y, z, 1e-12, ex.FIX, unknown)
        self.assertTrue(l <= -.25 and r >= .25)

    def test_bad_candidate_and_integer_checks(self):
        base = F(".53")
        w.tables.cache_clear()
        with patch.object(w, "_inverse", side_effect=lambda x: np.zeros_like(x)):
            b, a, _, radius = w.tables(9, base, F(0), F(".02"))
            self.assertTrue((a.sum(axis=-1) == w.P).all())
            self.assertTrue((radius[-1] > 0).all())
        w.tables.cache_clear()
        self.assertTrue((32*w.Q+1)*10*w.P*w.S+15 < 2**63)
        self.assertLess(16*(F(12, 384*w.Q**4)+F(4, w.S))+F(1, 10**12), F(4096, 2**32))
        self.assertLess(66**281 * 2**150, math.factorial(281))
        self.assertLess(2**35*cal.D, 2**63)
        self.assertEqual(cal.interval([np.int64(2**62)], [1], 0), cal.FULL)

    def test_invalid_and_flat(self):
        x = [.5]*9
        for y, e in ((x, 0), (x, float("nan")), ([float("inf")]*9, 0), (x, -1), ([], 0)):
            self.assertEqual(cal.interval(x, y, e), cal.FULL)
        with self.assertRaises(ValueError):
            cal.Frame((.69, .8))
        self.assertEqual(cal.limit_step(.4, (-.2, -.1)), 0)
        self.assertEqual(cal.limit_step(-.4, (-.2, -.1)), -.1)

    def test_archive(self):
        with (HERE/"cases.csv").open(encoding="utf-8") as src:
            rows = list(csv.DictReader(src))
        results = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 1152)
        for row in rows:
            for k, v in row.items():
                if k == "m" or (k == "shift" and v == "0"):
                    row[k] = int(v)
                elif k not in ("scene", "group"):
                    row[k] = float(v)
        self.assertEqual(ex.summary(rows), results)
        j, tv = [results["methods"][name] for name in ("joint", "tv")]
        self.assertEqual((j["missed"], j["wrong"], results["steps"]["capped_adverse"]), (0, 0, 0))
        self.assertLessEqual(j["mean"], .75*tv["mean"])
        self.assertGreaterEqual(j["signed"]-tv["signed"], .15*j["nonzero"])
        self.assertGreaterEqual(j["below_01"], 100)
        self.assertLess(ex.peak_bytes(), 500_000_000)


if __name__ == "__main__":
    main(verbosity=2)
