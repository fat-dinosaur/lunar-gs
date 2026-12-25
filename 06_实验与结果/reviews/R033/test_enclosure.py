"""只用人工面与人工位移复查数值包络及固定处理规则。"""
from fractions import Fraction as Q
import unittest
import numpy as np

from enclosure import I, PI, U, disc, exact
from locked import ORBITS, vectors
from aperture import EAST, SOUTH, integral
from verify import as_interval, bounds, center


class Enclosure(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones_like(EAST, dtype=bool)

    def contains(self, interval, q):
        self.assertLessEqual(Q(interval.lo, U), q)
        self.assertGreaterEqual(Q(interval.hi, U), q)

    def test_directed(self):
        for a in (Q(-7, 9), Q(0), Q(4, 7)):
            x = as_interval(a)
            self.contains(abs(x), abs(a))
            for b in (Q(5, 3), Q(1, 11)):
                y = as_interval(b)
                for z, val in ((x+y, a+b), (x-y, a-b), (x*y, a*b), (x/y, a/b)):
                    self.contains(z, val)
                    lo, hi = map(Q, bounds(z))
                    self.assertLessEqual(lo, val)
                    self.assertLessEqual(val, hi)
        self.assertGreater(PI.lo, exact(3.))
        self.contains(PI, Q("3.14159265358979323846264338327950288419716939937510"))
        self.assertLess((PI.hi-PI.lo)/U, 1e-35)

    def test_affine_and_tangencies(self):
        h = 5*EAST-3*SOUTH+4500.
        for x, y in ((0, 0), (1, 0), (-1, -1), (2.5, .5), (Q(7, 8), Q(1, 64)),
                     (1-Q(1, 2**90), 0), (1+Q(1, 2**90), 0), (93., 93.)):
            (val, _), = disc((h,), self.mask, (x, y))
            self.contains(val, Q(4500)+5*Q(x)-3*Q(y))
            self.assertLess((val.hi-val.lo)/U, 1e-30)

    def test_kink_and_hat(self):
        hat = np.zeros_like(EAST)
        hat[64, 64] = 1
        fields = (abs(EAST), abs(SOUTH), hat)
        expect = (I(10*U)/3, I(10*U)/3, I(9*U)/25)
        for (value, _), target in zip(disc(fields, self.mask, (0, 0)), expect):
            # 前两项为 4R/(3π)，帽函数为 1.5²/(π R²)。
            prod = value*PI
            self.assertLessEqual(prod.lo, target.hi)
            self.assertGreaterEqual(prod.hi, target.lo)
            self.assertLess((prod.hi-prod.lo)/U, 1e-30)

    def test_random_facets(self):
        rng = np.random.default_rng(33)
        for _ in range(24):
            z = rng.normal(size=EAST.shape)
            xy = tuple(map(float, rng.uniform(-60, 60, 2)))
            (val, _), = disc((z,), self.mask, xy)
            self.assertLess(abs(integral(z, self.mask, xy).signed-val.lo/U), 1e-11)

    def test_invalid(self):
        with self.assertRaises(ArithmeticError):
            disc((EAST,), self.mask, (93.5, 0))
        self.mask[64, 67] = False
        with self.assertRaises(ArithmeticError):
            disc((EAST,), self.mask, (.5, 0))

    def test_exact_screen(self):
        self.assertEqual(center(type("B", (), {"es": (.5, 0.)}), ((0, 0), (0, 0)))[2], 0)
        cases = {(str(r), str(o)): ([], {"shifts_es_m": [[r, Q(1, 2**30)], [0, r]]})
                 for r in (3, 6) for o in ORBITS}
        _, log = vectors(cases)
        self.assertEqual(sum(v["shrink"] for v in log), 16)
        self.assertTrue(all(v["worst_disk_excess_m2"] <= 0 for v in log))
        cases["3", "1028"][1]["shifts_es_m"][0] = [3, 1]
        with self.assertRaises(ValueError):
            vectors(cases)


if __name__ == "__main__":
    unittest.main(verbosity=2)
