"""Additional synthetic checks. They are safeguards, not the universal proof."""
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from unittest import TestCase

from bounds import S, ZERO, ONE, HALF, I, at, Z, kernel, pt, rational
from cert import grid, contract
from audit import read


def determinant(a):
    """Laplace expansion, no divisions."""
    if len(a) == 1:
        return a[0][0]
    return sum((-1)**j*x*determinant([r[:j]+r[j+1:] for r in a[1:]]) for j, x in enumerate(a[0]))


def value(t, b=ONE):
    return kernel(t, b)[0]


class Independent(TestCase):
    def test_arithmetic(self):
        cases = [Fraction(i, j) for i in (-13, -1, 0, 1, 23) for j in (3, 7, 13)]
        def contains(x, y):
            self.assertTrue(x.lo <= S*y <= x.hi)
        for u in cases:
            for v in cases:
                x, y = (rational(t.numerator, t.denominator) for t in (u, v))
                contains(x*y, u*v)
                contains(x-y, u-v)
                contains((x+y).div(11), (u+v)/11)
                if u >= 0 and v > 0:
                    contains(x.ratio(y), u/v)
        self.assertEqual(I(-10, 17).absolute(), I(0, 17))

    def test_integral_splits(self):
        self.assertTrue(Z.lo > 2*S and Z.hi < 3*S)
        self.assertEqual(at(0)[0], HALF)
        for x in [ZERO, HALF, rational(1, 3), rational(-5, 7), pt(12*S), pt(-18*S), pt(1199*S//100)]:
            k, d, f = kernel(x, ONE)
            v, u, z = kernel(-x, ONE)
            self.assertTrue(k.overlaps(v) and d.overlaps(-u) and f.overlaps(ONE-z))
            for i, q in enumerate((k, d, f)):
                parts = sum(kernel(x+b, HALF)[i] for b in (HALF.div(2), -HALF.div(2)))
                self.assertTrue(q.overlaps(parts))

    def test_all_small_minors(self):
        # 923 nonempty square minors per shift, for one row design each.
        x = [rational(i, 2) for i in range(-2, 4)]
        for den in (8, 3, 2):
            t = [pt(j*S)+off for j in grid(3) for off in (ZERO, rational(1, den))]
            matrix = [[value(xi-tj) for tj in t] for xi in x]
            for k in range(1, 7):
                for rows in combinations(matrix, k):
                    for cols in combinations(range(6), k):
                        self.assertGreater(determinant([[r[j] for j in cols] for r in rows]).lo, 0)

    def test_extra_column(self):
        data = json.loads(Path(__file__).with_name("audit.json").read_bytes())
        for case in data["fresh"]:
            n = case["n"]
            a = rational(1, case["den"])
            r = case["center_units"]
            knots = [I(t-data["radius_units"], t+data["radius_units"]) for t in r]
            probes = [r[0]-S//2]+[(x+y)//2 for x, y in zip(r, r[1:])]+[r[-1]+S//2]
            for slot, t in enumerate(probes):
                x = knots+[pt(t)]
                left = [[value(z-j) for j in grid(n)] for z in x]
                sums = [[v+value(z-j-a) for v, j in zip(row, grid(n))] for row, z in zip(left, x)]
                for i in range(n):
                    aug = [row+[w[i]] for row, w in zip(sums, left)]
                    self.assertGreater(((-1)**(i+slot)*determinant(aug)).lo, 0)

    def test_weight_and_q_rejected(self):
        data, _ = read("roots.json")
        for m in (1, 2, 4, 8):
            x = [v*(S//10**30) for v in data[str(m)]["aligned"]]
            for i in (2*m+2, -1):
                y = x[:]
                y[i] -= S//10**8
                with self.assertRaisesRegex(ArithmeticError, "failed contraction"):
                    contract(y, 2*m+1, HALF, True)
