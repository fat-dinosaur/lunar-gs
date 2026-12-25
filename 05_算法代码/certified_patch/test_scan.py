"""Seed-free analytic checks. No experimental scene is instantiated."""
from fractions import Fraction as F
from itertools import product
from math import ceil, floor
import unittest

import numpy as np

if __package__:
    from .scan import Outer, _remaining, propagate, scan, shorten, Q, T
    from .artificial import integrate
else:
    from scan import Outer, _remaining, propagate, scan, shorten, Q, T
    from artificial import integrate


def scalar_forbidden(y, a, b, L, shift_a, shift_b, x):
    # Independent half-lines in Fractions. Solve inequalities in the original
    # camera parameterization, without the optimized form or any array arithmetic.
    ks = [(1+b*p)/(1+a*p) for p in (-L, L)]
    m, M = min(ks), max(ks)
    bans = []
    for w, v in product((1, 2), repeat=2):
        for i, j in product(range(len(y[0])-w+1), range(len(y[1])-v+1)):
            left, low = F(2*i-1, 2), F(2*j-1, 2)
            first = F(int(sum(y[0][i:i+w])), Q)
            other = F(int(sum(y[1][j:j+v])), Q)
            e = min(M*first+v-other, M*(w-first)+other)
            if min(m*w, v) <= e:
                continue
            low_limits, high_limits = [], []
            for k in ks:
                # Q + k*(r-P) > low+e, Q + k*(l-P) < low+v-e
                slope = b-k*a
                r = (low+e-x+shift_b-k*(left+w-x-shift_a))/slope
                l = (low+v-e-x-shift_b-k*(left-x+shift_a))/slope
                low_limits.append(r if slope > 0 else l)
                high_limits.append(l if slope > 0 else r)
            bans.append((ceil(T*max(low_limits)), floor(T*min(high_limits))))
    return bans


class Tests(unittest.TestCase):
    def test_exact_boundaries(self):
        lo, hi = np.array([-8, 0, 2, 7]), np.array([0, 5, 7, 9])
        self.assertEqual(_remaining(lo, hi, 8), [(-8, -8), (0, 0), (7, 7)])
        self.assertEqual(_remaining(np.array([-10]), np.array([10]), 8), [])

    def test_chain(self):
        o = Outer(((((-300, 300),), ((-290, -180), (30, 200)), ((111, 111),)),))
        p = propagate(o)
        self.assertEqual(p.rows[0], (((-17, 239),), ((47, 175),), ((111, 111),)))
        self.assertTrue(propagate(Outer(((((0, 0),), ((70, 91),)),))).empty)

    def test_analytic_integral(self):
        line = [(F(x), F(x, 5), F(x+5, 20)) for x in (-5, 0, 2, 11)]
        for s in (F(-1, 2), F(1, 3), F(0)):
            values = integrate(line, s, 5)
            self.assertEqual(values, [(F(i)/(1+s/5)+5)/20 for i in range(-1, 6)])

    def test_literal_inequalities(self):
        data = np.array([[110, 410, 3580, 3780, 2048], [2048, 300, 100, 3140, 3880]])
        for a, b, da, db in ((F(-1, 2), F(1, 2), F(0), F(0)),
                             (F(1, 5), F(4, 5), F(1, 20), F(1, 12))):
            z = data[:, None, :]
            result = scan(z, z, slopes=(a, b), shift_m=(da, db),
                          scales=(1, 2), linked=False)
            for x, point in enumerate(result.rows[0]):
                bans = scalar_forbidden(data, a, b, F(1, 4), da, db, x)
                bans += scalar_forbidden(data[::-1], b, a, F(1, 4), db, da, x)
                # Include every endpoint as well as all intervening open pieces.
                for t in range(-8*T, 8*T+1):
                    self.assertEqual(any(l*2 <= t <= r*2 for l, r in point),
                                     not any(l*2 < t < r*2 for l, r in bans))

    def test_known_curve_and_reversal(self):
        line = [(F(i), F(min(i, 6-i), 6), F((i*5) % 7, 6)) for i in range(-8, 16)]
        a, b = F(-1, 3), F(2, 5)
        codes = np.array([[int(v*Q) for v in integrate(line, s, 7)[1:-1]]
                          for s in (a, b)])[:, None, :]
        hi = np.minimum(codes+1, Q)
        out = scan(codes, hi, slopes=(a, b), slope="1/6")
        self.assertEqual(out, scan(codes[::-1], hi[::-1], slopes=(b, a), slope="1/6"))
        for i, intervals in enumerate(out.rows[0]):
            t = F(min(i, 6-i)*T, 6)
            self.assertTrue(any(l <= t <= r for l, r in intervals))
        full = scan(codes, hi, slopes=(a, a))
        self.assertEqual(full.rows[0][2], ((-4*T, 4*T),))

    def test_gate(self):
        out = Outer(((((1, 25), (52, 90)), ((-80, -9),), ((-33, -30), (1, 40))),))
        init = np.zeros((1, 3))
        cand = np.array([[1., -1/64, .75]])
        np.testing.assert_array_equal(shorten(out, init, cand), init)
        choice = shorten(out, init, cand, verified_nonempty=True)
        np.testing.assert_array_equal(choice, [[1/T, -1/64, 0.]])
        empty = Outer((((), ((-80, -9),), ((-33, -30), (1, 40))),))
        np.testing.assert_array_equal(shorten(empty, init, cand, verified_nonempty=True), init)

    def test_invalid_camera_and_budget(self):
        a = np.ones((2, 1, 3), dtype=int)
        for opt in (dict(slope=2), dict(shift_m=(0, -1)), dict(cap_m=-1)):
            with self.assertRaises(ValueError):
                scan(a, a, **opt)
        with self.assertRaises(TypeError):
            scan(a, a, slope=.1)
        with self.assertRaises(OverflowError):
            scan(a, a, gsd_m=10**50)
        with self.assertRaises(ValueError):
            scan(a, a-1)


if __name__ == "__main__":
    unittest.main()
