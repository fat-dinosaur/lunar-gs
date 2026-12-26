"""Synthetic tests. No prediction or revealed data is opened here."""
from itertools import product
import unittest
from fractions import Fraction as F
import numpy as np
from certificate import S, actions, canonical, controls, diff, maximum
from measure import compare, masks, recovered, signed, thresholds

Z = np.zeros((33, 33), dtype=np.int64)


class Tests(unittest.TestCase):
    def test_edges(self):
        for x, y in product(range(14, 19), repeat=2):
            d, r = masks(x, y)
            i, j = np.indices(d.shape)
            self.assertEqual(signed(2*j-3*i+12, d, r), 0)
            self.assertEqual(signed(d*S, d, r), 1)
            self.assertEqual(signed(r*S, d, r), -1)
            self.assertTrue(d[y, x+2] and not d[y+1, x+2])
            self.assertTrue(r[y-13, x+14] and not r[y+12, x+12])
        for sign in (1, -1):
            self.assertEqual(recovered(sign*F(1, 4), sign), 1)
            self.assertEqual(recovered(-sign, sign), 0)
            self.assertEqual(recovered(sign*(F(1, 4)-F(1, S)), sign), 0)
        baseline = dict(height=F(1, 50), contrast=F(1, 100))
        a = dict(height=F(0), contrast=F(0), moved=55, recovered=1)
        self.assertEqual(sum(thresholds(baseline, a).values()), 4)
        a.update(moved=54, height=F(1, S), contrast=F(1, S))
        self.assertEqual(sum(thresholds(baseline, a).values()), 1)
        d = dict(height=F(1, 200), contrast=0, relief=0)
        self.assertTrue(compare(d))
        for n in d:
            self.assertFalse(compare({**d, n: d[n]-F(1, S)}))

    def test_tie_and_improvement(self):
        cluster = [4, 8, 12, 16, 20, 24]
        t, target, x = Z.copy(), Z.copy(), Z.copy()
        t[0, cluster] = S//8
        t[0, 28] = S//4
        target[0, cluster[:3]] = S//8
        x[0, 28] = target[0, 28] = S//8
        tied = x.copy()
        tied[0, cluster] = S//8
        self.assertEqual(abs(x-target).sum(), abs(tied-target).sum())
        for sign in (1, -1):
            b = sign*t
            canonical(sign*x, sign*target, Z, b, b, 1)
            actions(sign*tied, Z, b, b, 1)
            with self.assertRaisesRegex(ValueError, "nonoptimal"):
                canonical(sign*tied, sign*target, Z, b, b, 1)
            with self.assertRaisesRegex(ValueError, "nonoptimal"):
                canonical(sign*x, sign*tied, Z, b, b, 1)

    def test_slope_and_one_tick(self):
        t = Z.copy()
        t[:, 2] = S//4
        one = maximum(Z, t, t, 1)
        two = maximum(Z, t, t, 2)
        extra, k = controls(Z, t, t, one)
        self.assertTrue((k == 1024).all() and np.array_equal(two, one))
        for name in ("raw15", "raw2"):
            with self.assertRaisesRegex(ValueError, "slope"):
                actions(extra[name], Z, t, t, 2)
        less = one.copy()
        less[0, 2] -= 1
        with self.assertRaisesRegex(ValueError, "nonoptimal"):
            canonical(less, t, Z, t, t, 1)
        wrong = Z.copy()
        wrong[:, 16] = 1
        with self.assertRaisesRegex(ValueError, "contrast"):
            actions(wrong, Z, Z+S//8, Z+S//4, 2)
        with self.assertRaisesRegex(ValueError, "point"):
            actions(wrong, Z, Z, Z, 2)
        mixed = t.copy()
        mixed[0, 30] = -S//4
        with self.assertRaisesRegex(ValueError, "mixed"):
            maximum(Z, mixed, mixed, 2)

    def test_small_exhaustion(self):
        # Complete enumeration on a three-column subproblem with half-slope ticks.
        u = S//8
        t = Z.copy()
        t[:, 1:4] = u*np.array([1, 2, 1])
        options = []
        for row in product(range(3), range(5), range(3)):
            values = np.array(row)*u
            if abs(np.diff(values)).max() <= S//4:
                options.append(values)
        for target in product((0, 2, 4), repeat=3):
            p = u*np.array(target)
            order = sorted(options, key=lambda a: (abs(a-p).sum(), *a))
            for sign in (-1, 1):
                v, aim = Z.copy(), Z.copy()
                v[0, 1:4], aim[0, 1:4] = sign*order[0], sign*p
                canonical(v, aim, Z, sign*t, sign*t, 2)
                v[0, 1:4] = sign*order[1]
                with self.assertRaisesRegex(ValueError, "nonoptimal"):
                    canonical(v, aim, Z, sign*t, sign*t, 2)

    def test_symmetric_cancellation(self):
        # Each signed error shrinks or stays, while an initially exact mean is spoiled.
        t, v = Z.copy(), Z.copy()
        t[:, 12], t[:, 20], t[:, 16] = 0, S//4, S//8
        v[:, 20] = S//8
        actions(v, Z, t, t, 1)
        self.assertTrue((abs(diff(t-v)) <= abs(diff(t))).all())
        self.assertTrue((diff(t)[:, :2].sum(axis=1) == 0).all())
        self.assertTrue((diff(t-v)[:, :2].sum(axis=1) != 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
