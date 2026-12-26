"""BI01 small independent active-set enumeration and exact certificate checks."""
from fractions import Fraction as F
from itertools import combinations
import unittest

from exact import ExactLine, minimum_error, upper, Q, TAPS


def vertices(y, taps, error):
    n = len(y)+2
    planes = []
    for j in range(n):
        a = [int(i == j) for i in range(n)]
        planes.extend([a+[Q], [-v for v in a]+[0]])
    for j, code in enumerate(y):
        for sign in (1, -1):
            a = [0]*n
            a[j:j+3] = [sign*w for w in taps]
            planes.append(a+[sum(taps)*(sign*code+error)])
    result = set()
    for block in combinations(planes, n):
        m = [[F(v) for v in row] for row in block]
        for i in range(n):
            pivot = next((j for j in range(i, n) if m[j][i]), None)
            if pivot is None:
                break
            m[i], m[pivot] = m[pivot], m[i]
            m[i] = [v/m[i][i] for v in m[i]]
            for j in range(n):
                if j != i and m[j][i]:
                    m[j] = [v-m[j][i]*p for v, p in zip(m[j], m[i])]
        else:
            z = tuple(r[-1] for r in m)
            if all(sum(a*b for a, b in zip(row, z)) <= row[-1] for row in planes):
                result.add(tuple(v/Q for v in z))
    return result


class ExactTests(unittest.TestCase):
    def test_independent_vertices(self):
        for y, taps, e in [
                ([2048], TAPS, 1), ([0, 0], TAPS, 1),
                ([19, 23], TAPS, F(1, 2)), ([0, 4096], TAPS, 1),
                ([3585, 511], TAPS, 1), ([4096, 0], (-1, 10, -1), 1),
                ([1400, 2000], (1, 2, 1), 1), ([182, 91], (0, 0, 2), 0),
                ([35, 8], (-1, 3, 2), 1)]:
            with self.subTest(y=y, taps=taps):
                points = vertices(y, taps, e)
                obj = ExactLine(y, e, taps)
                self.assertEqual(bool(points), obj.feasible)
                for k in range(1, len(y)+1):
                    for i in range(len(y)-k+1):
                        if points:
                            vals = [sum(p[1+i:1+i+k]) for p in points]
                            self.assertEqual(obj.interval(i, k, audit=True), (min(vals), max(vals)))
                if points:
                    d = [(-1)**i*(i+1) for i in range(len(y)+2)]
                    result = obj.support(d)
                    self.assertTrue(obj.verify(d, result))
                    self.assertEqual(result.value,
                                     max(sum(a*b for a, b in zip(p, d)) for p in points))
                else:
                    self.assertLess(upper(y, [0]*(len(y)+2), obj.separation, e, taps), 0)
                    with self.assertRaises(ValueError):
                        obj.all_bounds()

    def test_contiguous_bright_step(self):
        y = [Q]*16+[3585, 511]+[0]*15
        self.assertEqual(minimum_error(y), 1)
        line = ExactLine(y)
        for i, v in enumerate((1, 1, 0, 0), 15):
            self.assertEqual(line.interval(i, audit=True), (v, v))
        self.assertEqual(line.interval(15, 4, audit=True), (2, 2))
        y[17] -= 1
        self.assertEqual(minimum_error(y), F(13, 7))
        self.assertFalse(ExactLine(y).feasible)
        self.assertTrue(ExactLine(y, F(13, 7)).feasible)

    def test_nonempty_boundary(self):
        self.assertEqual(minimum_error([0, Q]), 512)
        self.assertTrue(ExactLine([0, Q], 512).feasible)
        self.assertFalse(ExactLine([0, Q], F(1023, 2)).feasible)
        self.assertEqual(minimum_error([0, Q], (-1, 10, -1)), 0)

    def test_dark_and_bright(self):
        dark = ExactLine([0]*33)
        light = ExactLine([Q]*33)
        for k, value in ((1, F(4, 3*Q)), (2, F(16, 7*Q))):
            self.assertEqual(dark.interval(0, k, audit=True), (0, value))
            self.assertEqual(light.interval(0, k, audit=True), (k-value, k))

    def test_validation(self):
        for y in ([False], [1.], [Q+1], [], [-1]):
            with self.assertRaises(ValueError):
                ExactLine(y)
        with self.assertRaises(ValueError):
            ExactLine([1], -1)
        with self.assertRaises(ValueError):
            ExactLine([1], taps=(1, 2, -3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
