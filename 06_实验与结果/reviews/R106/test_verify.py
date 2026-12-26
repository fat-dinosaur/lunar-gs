"""R106 boundary and falsification tests. No external inputs."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as v  # noqa: E402


class Independent(unittest.TestCase):
    def contains(self, b, truth):
        self.assertLessEqual(Fraction(b.lo, v.S), truth)
        self.assertGreaterEqual(Fraction(b.hi, v.S), truth)

    def test_directed(self):
        for j in range(-6, 7):
            for k in range(1, 8):
                a, b = v.box(j, 7), v.box(k, 9)
                self.contains(a*b, Fraction(j*k, 63))
                self.contains(a/b, Fraction(j*9, 7*k))
                self.contains(a-b, Fraction(j*9-k*7, 63))
        for x in (v.box(0), v.box(1, 100), v.box(1, 3), v.box(5)):
            y = x.sqrt()
            self.assertLessEqual(y.lo**2, x.lo*v.S)
            self.assertGreaterEqual(y.hi**2, x.hi*v.S)
        with self.assertRaises(ValueError):
            v.box(-1).sqrt()
        with self.assertRaises(ValueError):
            _ = 1/v.span(0, 1)

    def test_series(self):
        self.assertEqual(v.log(v.box(1)), v.box(0))
        self.contains(v.log(v.box(5, 4))+v.log(v.box(4, 5)), 0)
        with self.assertRaises(ValueError):
            v.atanh(v.box(1))

    def test_moments(self):
        h = v.box(1, 3)
        ms = v.moments(h)
        # M4, M6 also obtained by differentiating E[1/(x+s)] in x=p^2.
        self.contains(ms[4], Fraction(5, 27))
        self.contains(ms[6], Fraction(11, 81))
        ez = list(v.powers_z(v.box(0), ms))
        for n, z in enumerate(ez):
            self.contains(z, Fraction(1, 2**n))
        f, fd = v.point(h, v.box(0), ms)
        self.assertGreater((1-fd).lo, 0)  # 1 - F_d = 2h/sqrt(1-h^2) for d=0
        self.contains((1-fd)*(1-fd), Fraction(1, 2))
        self.assertLess(f.hi, 0)

    def test_bad_mesh(self):
        with self.assertRaises(ValueError):
            v.strip(5, True)
        with self.assertRaises(ValueError):
            v.on_path(v.box(1, 20))

    def test_strict_value(self):
        f, _ = v.point(v.H, v.D, v.moments(v.H))
        for candidate in (v.LOW-1, v.LOW+1):
            with self.assertRaises(ValueError):
                v.bracket(f, candidate)
        with self.assertRaises(ValueError):
            v.bracket(2*v.log(v.box(v.LOW, v.DEN)))


if __name__ == "__main__":
    unittest.main()
