"""Exact identities and adverse cases, independent of search.py."""
import importlib.util
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v139", HERE/"verify.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
ROWS = v.load(HERE/"candidates.json")


def power_at(p, x):
    return sum(c*x**j for j, c in enumerate(p))


def bezier_at(values, den, x):
    d = len(values)-1
    return sum(a*comb(d, i)*x**i*(1-x)**(d-i) for i, a in enumerate(values))/Q(den)


def cosines(x, y, count):
    # Real parts of (x+iy)^j via complex multiplication on rational circle points.
    a, b = Q(1), Q(0)
    for _ in range(count):
        yield a
        a, b = a*x-b*y, a*y+b*x


class ExactTests(unittest.TestCase):
    def test_all(self):
        self.assertEqual(len(v.audit(ROWS)), 13)

    def test_four(self):
        h, e = v.reference(4)
        low, high = Q(sum(h)-e, v.A), Q(sum(h)+e, v.A)
        self.assertGreater(low**2, 2)
        self.assertLess((low**2-2)**2, 2)
        self.assertGreater((high**2-2)**2, 2)
        self.assertEqual(v.powers(4, [0, 1, 0, 0], []), [0, 1, 0, 0])

    def test_power_conversion(self):
        for r in ROWS:
            if "kernel" in r:
                continue
            n, b = r["N"], r["b"]
            h, _ = v.reference(n)
            p = v.powers(n, h, b)
            for x, y in [(Q(0), Q(1)), (Q(1), Q(0)), (Q(3, 5), Q(4, 5)), (Q(-5, 13), Q(12, 13))]:
                c = list(cosines(x, y, len(p)+1))
                base = sum(a*c[j] for j, a in enumerate(h))
                correction = c[n]*sum(a*c[2*j+1] for j, a in enumerate(b))*Q(v.A, v.S)
                self.assertEqual(power_at(p, x), base-correction)

    def test_children(self):
        for i in (1, 5, 11):
            row = ROWS[i]
            n = row["N"]
            p = v.powers(n, v.reference(n)[0], row["b"])
            controls, den = v.bernstein(p)
            for side, child in enumerate(v.split(controls)):
                for t in (Q(0), Q(1, 3), Q(1)):
                    x = (t+side)/2
                    y = power_at(p, x)
                    self.assertEqual(bezier_at(controls, den, x), y)
                    self.assertEqual(bezier_at(child, den << (len(p)-1), t), y)

    def test_missed_peak(self):
        h, e = v.reference(4)
        p = v.powers(4, h, [4*v.S])
        limit = 5*v.D//2
        for x in [Q(0), Q(1, 2), Q(1)]:
            self.assertLess((abs(power_at(p, x))+e)*v.D, limit*v.A)
        self.assertGreater((abs(power_at(p, Q(3, 4)))-e)*v.D, limit*v.A)
        with self.assertRaisesRegex(ValueError, "primal endpoint"):
            v.cover(p, e, limit)

    def test_opposite_dual_sign(self):
        x, w = [Q(1), Q(1, 2)], [Q(1), Q(-1, 4)]
        v.check_weights(x, w, [Q(1, 5), Q(4, 5)])
        with self.assertRaisesRegex(ValueError, "dual moment"):
            v.check_weights(x, w, [Q(1, 5), Q(-4, 5)])

    def test_support(self):
        with self.assertRaisesRegex(ValueError, "zero weight function"):
            v.verify(dict(ROWS[1], u=[0, v.S]))
        for u in ([v.S, v.S], [v.S, v.S+1], [-1, v.S]):
            with self.assertRaisesRegex(ValueError, "dual points"):
                v.verify(dict(ROWS[1], u=u))

    def test_false_endpoints(self):
        row = ROWS[1]
        with self.assertRaisesRegex(ValueError, "dual lower"):
            v.verify(dict(row, lower=row["upper"]))
        with self.assertRaisesRegex(ValueError, "primal endpoint"):
            v.verify(dict(row, upper=row["lower"]))

    def test_saturation(self):
        with self.assertRaisesRegex(ValueError, "kernel length"):
            v.verify(dict(ROWS[2], kernel=7))
        with self.assertRaisesRegex(ValueError, "saturation degree"):
            v.saturation(7, 2, 14)

    def test_manifest(self):
        with self.assertRaisesRegex(ValueError, "case count"):
            v.audit(ROWS[1:])
        with self.assertRaisesRegex(ValueError, "case order"):
            v.audit([ROWS[0], ROWS[0], *ROWS[2:]])
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            v.distinct([("u", 0), ("u", 1)])
        with self.assertRaisesRegex(ValueError, "integer field"):
            v.verify(dict(ROWS[1], k=True))


if __name__ == "__main__":
    unittest.main()
