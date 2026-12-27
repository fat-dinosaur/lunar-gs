"""Counterexamples and an independent high-precision reconstruction of the limiting tests."""
import csv
from decimal import Decimal as D, localcontext
from functools import lru_cache
import math
import unittest

import numpy as np
from bounds import sc, around, I
from gate import chip, masks, limits, native_box
from proof import pair, HERE
from evaluate import GROUPS, PIDS

PI = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286")


def trig(x):
    s, c, t, u = x, D(1), x, D(1)
    for k in range(1, 50):
        t *= -x*x / D((2*k)*(2*k+1))
        u *= -x*x / D((2*k-1)*(2*k))
        s += t
        c += u
    return s, c


@lru_cache(None)
def unit(e, n):
    rad = PI/180
    a, b = trig((D("291.2747045")-360)*rad+D(e)/(1737400*trig(D("-50.94")*rad)[1]))
    s, c = trig(D("-50.8045453")*rad+D(n)/1737400)
    return c*b, c*a, s


def independent_sample(cam, e, n, h):
    """Decimal, binary search on row-plane sign. No float solver or inverse helper."""
    xyz1 = (D(1), *(a*(D(1737400)+D(h))-D(float(b)) for a, b in zip(unit(e, n), cam._p0)))

    def at(axis, j):
        return sum(a*D(float(b)) for a, b in zip(xyz1, cam._m[axis, :, j]))

    i, j = 0, len(cam.knots)-1
    a, b = at(0, i), at(0, j)
    if a*b >= 0:
        raise AssertionError("unbracketed")
    while i+1 < j:
        m = (i+j)//2
        x = at(0, m)
        if x*a > 0:
            i, a = m, x
        else:
            j, b = m, x
    t = a/(a-b)
    y, z = [at(axis, i)*(1-t)+at(axis, j)*t for axis in (1, 2)]
    f, k, pitch, bore = [D(float(x)) for x in (cam.f, cam.k, cam.pitch, cam.bore)]
    yu = f*y/z
    return 2*yu/(1+(1-4*k*yu*yu).sqrt())/pitch+bore-1


class Gate(unittest.TestCase):
    def test_high_precision_limits(self):
        checks = 0
        with localcontext() as ctx:
            ctx.prec = 70
            for ep in "AB":
                with pair("primary", ep) as cams:
                    for pid, cam in cams.items():
                        for k in range(-7, 8):
                            low, high = limits(pid, 164, k)
                            for h, expect in ((low-.25, False), (low, True),
                                              (high, True), (high+.25, False)):
                                vals = [independent_sample(cam, e, k*256+y, h)
                                        for e in (-164, 164) for y in (-164, 164)]
                                margin = min(min(vals)-cam.span[0]+D(".5"),
                                             cam.span[1]-D(".5")-max(vals))
                                self.assertEqual(margin > D("64.01"), expect)
                                checks += len(vals)
        self.assertEqual(checks, 960)

    def test_intervals(self):
        with localcontext() as ctx:
            ctx.prec = 70
            self.assertRaises(ValueError, sc, around(-1.25))
            for x in np.linspace(-1.25, -.000001, 37):
                # At the closed endpoint one ULP of widening leaves the approved quadrant.
                for a, ref in zip(sc(I(x) if x == -1.25 else around(x)), trig(D(float(x)))):
                    self.assertLessEqual(D(float(a.l)), ref)
                    self.assertGreaterEqual(D(float(a.u)), ref)
        self.assertRaises(ValueError, lambda: I(1)/I(-.1, .1))
        self.assertRaises(ValueError, lambda: sc(I(-4.)))

    def test_grid_and_masks(self):
        with (HERE/"masks.csv").open(encoding="ascii") as f:
            grid = list(csv.DictReader(f))
        for d in (0, 64, 100, 164):
            h = -11000
            for row in (r for r in grid if int(r["half_m"]) == d):
                self.assertEqual(int(row["first_m"]), h)
                while h <= int(row["last_m"]):
                    masks_here = {}
                    for name in PIDS:
                        m = sum(1 << (k+7) for k in range(-7, 8)
                                if (interval := limits(name, d, k))[0] <= h <= interval[1])
                        masks_here[name] = m
                    for name in ("A", "B", "AB"):
                        m = 32767
                        for p in GROUPS[name]:
                            m &= masks_here[p]
                        masks_here[name] = m
                    self.assertTrue(all(int(row[key], 16) == val for key, val in masks_here.items()))
                    h += 10
            self.assertEqual(h, 11010)
        for name in GROUPS:
            a, b = limits(name)
            self.assertEqual(masks(a, b, group=name), (32767, 0, 0))
            self.assertNotEqual(masks(a-.25, group=name).rejected, 0)
            self.assertNotEqual(masks(b+.125, group=name).unresolved, 0)
            self.assertEqual(masks(-11000, 11000, group=name).rejected, 32767)
        self.assertRaises(ValueError, masks, 20, 10)

    def test_native_bounds(self):
        with (HERE/"chips.csv").open(encoding="ascii") as f:
            for row in csv.DictReader(f):
                pid, k = row["pid"], int(row["k"])
                self.assertEqual(int(row["test_hex"], 16) & 31, 1)
                self.assertGreater(min(float(row["span_u_px"]), float(row["span_v_px"])), 96.)
                for mode in ("local", "own", "both"):
                    x, y, v, w = native_box(pid, k, mode)
                    lo, hi = (24, 5024) if pid.endswith("RC") else (40, 5040)
                    self.assertTrue(lo <= x <= int(row["sample0"]) <= y-96 <= hi-96)
                    self.assertTrue(0 <= v <= int(row["line0"]) <= w-96 <= 52224-96)
        self.assertEqual(chip(PIDS[0], 71., 47.), (24, 120, 0, 96))
        self.assertRaises(ValueError, chip, PIDS[0], 4976., 47.)
        self.assertEqual(chip(PIDS[0], math.nextafter(4976., 0.), 47.).u_stop, 5024)

    def test_sweep_rate(self):
        # Loose outward constants used only to design an A-only height trial grid.
        import json
        record = json.loads((HERE/"audit.json").read_text("ascii"))
        for i, pid in enumerate(PIDS[:2]):
            s = record["cameras"][pid]["signs"]
            a, b = s["column_derivatives"]["height"]
            self.assertTrue(.334 < min(abs(a), abs(b)) <= max(abs(a), abs(b)) < .405)
            self.assertTrue(a*b > 0 and (-1)**i*a > 0)
            self.assertLess(max(map(abs, s["line_derivatives"]["height"])), .027)
            self.assertTrue(49760 < s["front_m"][0] < s["front_m"][1] < 72185)
        self.assertGreater(701/.00701*.334/72185, .46)
        self.assertLess(702/.00699*(1.006**2/.994)*.405/49760, .84)

    def test_counterexamples(self):
        # A single segment can have both endpoints inside yet fail internally.
        def crossing(h):
            v = h  # F(v,h) = v-h
            return h*(1-v)
        self.assertLess(max(crossing(0), crossing(1)), .2)
        self.assertGreater(crossing(.5), .2)
        # One shared plane cannot separate horizontal and vertical registration.
        e, n, te, tn, delta = 21, 55, 100, -100, 7
        def plane(x, y):
            return 4+x/8-y/16
        self.assertEqual(plane(e-te, n-tn)+delta, plane(e, n)+delta-te/8+tn/16)
        self.assertGreater(100-64, 64-100)  # no common x for +/-100 on a 128 m support


if __name__ == "__main__":
    unittest.main(verbosity=2)
