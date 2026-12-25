"""Deterministic synthetic tests. All comparisons below are exact."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
import json
import unittest

from examples import HERE, cases, displaced, pixel, step
from strip import (Model, Pixel, Scene, orders, outer_cell, point_bound, render,
                   solve, unpack, verify)
from vertical import envelope, moments


class TestStrip(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.proofs = json.loads((HERE/"proofs.json").read_text(encoding="utf-8"))

    def test_replay_and_new_solves(self):
        for name, g, expected in cases():
            with self.subTest(name=name):
                self.assertEqual(verify(Model(g), self.proofs[name]), expected)
                self.assertEqual(solve(g)[0], expected)

    def test_corrupted_proofs(self):
        for field in ("dual", "primal"):
            bad = deepcopy(self.proofs["single"])
            bad[0][field] = {}
            with self.assertRaises(ValueError):
                verify(Model(step("3/4")), bad)
        with self.assertRaises(ValueError):
            verify(Model(displaced(0)), [{"side": "empty", "dual": {}}])

    def test_full_width_unmerged_vs_saturation(self):
        for r, left, name in [("3/4", "1/4", "forced_jump"), ("3/4", None, "single")]:
            short = step(r, left, merged=True)
            long = replace(short, pixels=tuple(pixel(0, j, int(j >= 0)) for j in range(-4, 4))
                           +short.pixels[2:])
            self.assertEqual(solve(long)[0], solve(short)[0], name)

    def test_mass_mixture_before_observing(self):
        g = step("3/4")
        # Constant-in-x height per layer, black left, white right. Center of
        # view 1 is assigned to a different side of q in the two layers.
        def layer(y, z, h):
            return F(y), F(z), F(-4), F(h), [(F(4), 0, 0), (F(4), 1, 0)]
        half = F(1, 2)
        self.assertEqual(render(g, [layer(0, half, -1), layer(half, 1, 1)]), 0)
        self.assertEqual(render(g, [layer(0, 1, -half)]), -half)
        for h in (-1, 1):
            with self.assertRaises(ValueError):
                render(g, [layer(0, 1, h)])
        m = Model(g)
        decoded = m.strips(unpack(self.proofs["single"][1]["primal"], len(m.c)))
        self.assertGreaterEqual(len(decoded), 2)

    def test_moments_and_jacobian_with_two_nonzero_shears(self):
        # One unit black at slope -1 then one unit white at slope +1.
        # Both projected rectangles have width two and endpoints x=0,2.
        # White projected fractions are (1-s)/2, not the unweighted 1/2.
        g = Scene(("-1/3", "1/2"), 1, 1, (-1, 1), (0, 1),
                  [pixel(0, 0, "2/3", w=2), pixel(1, 0, "1/4", w=2)])
        sample = [(F(0), F(1), F(0), F(0), [(F(1), 0, -1), (F(1), 1, 1)])]
        self.assertEqual(render(g, sample), -1)
        self.assertEqual(solve(g)[0][0], -1)
        swapped = replace(g, s=g.s[::-1], pixels=tuple(replace(p, view=1-p.view) for p in g.pixels))
        self.assertEqual(solve(swapped)[0], solve(g)[0])

    def test_orders_coincidence_and_constant_slices(self):
        self.assertEqual(len(set(orders(((1, 2), (3, 4), (None,))))), 30)
        g = Scene((0, 0), 0, 0, (-2, 3), (-1, 0),
                  [pixel(i, 0, "1/3", y=-1) for i in (0, 1)])
        self.assertEqual(solve(g)[0], (-2, 3))
        self.assertIsNone(solve(replace(g, pixels=(g.pixels[0], pixel(1, 0, 1, y=-1))))[0])
        self.assertEqual(solve(replace(g, cap=(2, 2), pixels=()))[0], (2, 2))

    def test_wrong_offset_relaxation(self):
        # Independent offset choices in two equal strips average to zero.
        # Even matching their mean offset cannot certify a common offset.
        false = step("5/8", "3/8", merged=True)
        self.assertIsNone(solve(false)[0])
        coarse = outer_cell(false, (0, "1/4"), (0, 0))
        self.assertIsNotNone(solve(coarse)[0])
        for c in (-3, -1, 1, 3):
            g = replace(false, dx=(0, F(c, 16)))
            self.assertIsNone(solve(outer_cell(g, (0, "1/16"), (0, 0)))[0])
        a = step(1, "3/4", merged=True, dx="-1/4")
        b = step("1/4", 0, merged=True, dx="1/4")
        both = a.pixels+tuple(replace(p, bottom=1, top=2) for p in b.pixels)
        for d in ("-1/4", 0, "1/4"):
            self.assertIsNone(solve(replace(a, dx=(0, d), pixels=both))[0])

    def test_shared_width(self):
        def run(w, values):
            obs = []
            for j, v in enumerate(values):
                obs.extend([pixel(0, -4*w, 0, j, 4*w), pixel(0, 0, 1, j, 4*w),
                            pixel(1, F(-1, 2), v, j, w)])
            return solve(Scene((0, "1/2"), 1, 0, (0, 0), (0, len(values)), obs))[0]
        self.assertEqual(run(1, ["1/2"]), (0, 0))
        self.assertEqual(run(2, ["3/4"]), (0, 0))
        for w in (1, F(3, 2), 2):
            self.assertIsNone(run(w, ["1/2", "3/4"]))

    def test_uncovered_ground_and_nonunit_rows(self):
        # Target [0,2] has a known observed first metre and an unobserved gap.
        g = replace(step("3/4"), target=(0, 2))
        self.assertEqual(solve(g)[0], (F(-3, 4), F(1, 2)))
        h = replace(g, pixels=tuple(replace(p, top=2) for p in g.pixels))
        self.assertEqual(solve(h)[0], (F(-1, 2), 0))
        loose = outer_cell(h, (0, "1/8"), (0, "1/4"), varying_size=True)
        # (1-1/4)*(2-1/2) / ((1+1/4)*(2+1/2)) = 9/25
        self.assertEqual(loose.pixels[-1].low, F(11, 100))
        self.assertEqual(loose.pixels[-1].high, 1)

    def test_vertical_sharpness(self):
        for K in [F(i, 4) for i in range(41)]+[F(1000)]:
            (lo, hi), profile = envelope(K)
            neg, pos, lip = moments(profile)
            self.assertEqual((lo, neg, pos-neg), (F(-1, 2), F(1, 2), hi))
            self.assertLessEqual(lip, K)
            if K <= 1:
                self.assertEqual(hi, lo)
            elif K >= 3:
                self.assertEqual(hi, -1/K)
            else:
                self.assertEqual(hi, lo+(K-1)**2/(8*K))
        interval = point_bound(envelope(1)[0], (0, 1), "1/2", 1)
        self.assertEqual(interval, (F(-3, 4), F(-1, 4)))
        for mid in interval:
            end = -1-mid
            self.assertEqual(moments([(0, end), (F(1, 2), mid), (1, end)]),
                             (F(1, 2), 0, 1))
        self.assertEqual(point_bound((0, 0), (0, 1), 2, 2), (-3, 3))

    def test_fail_closed(self):
        g = step("3/4")
        for updates in (dict(s=(0, 1)), dict(s=("-3/2", 0)), dict(L=-1), dict(cap=(2, 0)),
                        dict(q="NaN"), dict(target=(1, 1)), dict(dx=(1,))):
            with self.assertRaises(ValueError):
                replace(g, **updates)
        with self.assertRaises(ValueError):
            Pixel(1, 0, 1, 0, 1, "1/3", "1/4")
        with self.assertRaises(ValueError):
            Model(g, max_blocks=1)
        with self.assertRaises(ValueError):
            outer_cell(g, (0, -1), (0, 0))
        with self.assertRaises(ValueError):
            point_bound((0, 0), (0, 1), 0, -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
