"""Independent arithmetic and endpoint checks for R131. No numerical packages."""
import csv
from fractions import Fraction as F
from functools import lru_cache
from math import prod
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bounds as b
import verify as v


def arc(q):
    partial = sum(F((-1)**i, (2*i+1)*q**(2*i+1)) for i in range(70))
    return partial, partial+F(1, 141*q**141)


# pi/4 = atan(1/2)+atan(1/3), independent of the 5,239 formula.
PL, PU = [4*(x+y) for x, y in zip(arc(2), arc(3))]


@lru_cache(None)
def exact(R, ms):
    """Use the product for each individual sample and shift the infinite tail to finite sums."""
    nodes = [(2*i+1)**2 for i in ms]   # four times each squared node
    k = len(ms)-1
    ws = [F(4**k, prod(x-y for y in nodes if y != x)) for x in nodes]
    mass = sum(map(abs, ws))
    numerator = sum(F(2*n*4**(k+1), abs(prod(4*n*n-x for x in nodes))) for n in range(1, R+1))
    tail = abs(sum(w*sum((F(2, 2*(R-r)-1)-F(2, 2*(R+r)+3)) for r in range(j))
                   for j, w in zip(ms, ws)))
    return numerator, tail, mass


def exact_square(R, k, ell):
    ms = [j*ell for j in range(k+1)]
    xs = [F(2*m+1, 2) for m in ms]
    N = (k+1)*ell
    A = F(2*R+1, 2)
    B = 1+F(2, 2**min(6*R+3, 150)-1)
    C = sum(2*n/(A*A-n*n) for n in range(1, N+1))
    peaks, residuals = [], []
    for j, x in enumerate(xs):
        f = sum((-1)**((n-1)//ell)*2*n/(x*x-n*n) for n in range(1, N+1))
        if f*(-1)**(j+1) <= 0:
            raise ValueError("sign")
        peaks.append(abs(f))

        def disk(y):
            return abs(A*(x-y)/(A*A-x*y))

        p = F(1)
        for u, w in zip(xs, xs[1:]):
            p *= max(disk(y)*disk(-y) for y in (u, (u+w)/2, w))
        residuals.append((abs(f)-p*C)/(1+p*B))
    return min(min(peaks), max(residuals))


class TestBounds(unittest.TestCase):
    def encloses(self, box, a, z):
        self.assertLessEqual(box.lo, a*b.S)
        self.assertGreaterEqual(box.hi, z*b.S)

    def test_pi_prefix_rounding(self):
        self.encloses(b.PI, PL, PU)
        x = F(0)
        for n in range(301):
            self.encloses(b.U(n), x, x)
            x += F(2, 2*n+1)
        self.assertEqual(v.show(b.Box(-b.S//2-1, -b.S//2+1)), ("-0.500000001", "-0.499999999"))
        self.assertRaises(ValueError, b.U, -1)
        self.assertRaises(ValueError, b.Box, 9, 1)

    def test_large_prefix(self):
        # Start twice as far out and use a finer floor. Verify inclusion rather than rounded logs.
        h, scale = 2*b.H, 10**40
        x = F(sum((2*scale)//(2*r+1) for r in range(h)), scale)
        t = sum(F(2, (2*i+1)*3**(2*i+1)) for i in range(55))
        for e in (32, 64, 128, 1024):
            y = x+(e-17)*t
            self.encloses(b.U(1 << e), y-F(h+2, 24*h**3), y+F(h, scale)+F(1, 10**45))
        # Non-dyadic reference via the atanh series at 1/5.
        ln = sum(F(2, (2*i+1)*5**(2*i+1)) for i in range(42))
        self.encloses(b.log_unit(3, 2), ln, ln+F(1, 10**47))

    def test_direct_multi(self):
        for R, ms in [(1, (0, 1)), (8, (0, 2, 5, 8)), (15, (0, 1, 2, 8)),
                      (21, (0, 3, 10, 19)), (64, (0, 28, 56)), (128, (0, 55, 110)),
                      (4096, (0, 1681, 3362))]:
            n, t, w = exact(R, ms)
            self.assertGreater(t, 0)
            if R <= 128:
                # Directly sum 256 exterior terms and bound the remainder by integrals.
                m, k = R+256, len(ms)-1
                xs = [F((2*i+1)**2, 4) for i in ms]
                part = sum(2*q/prod(q*q-x for x in xs) for q in range(R+1, m+1))
                self.assertLessEqual(part+F(1, k*(m+1)**(2*k)), t)
                self.assertLessEqual(t, part+1/(k*(m*m-xs[-1])**k))
            W, N, T = b.multi_parts(R, ms)
            for power in range(len(ms)-1):
                self.assertEqual(sum(z*(i*i+i)**power for i, z in zip(ms, W)), 0)
            scale = sum(map(abs, W))/w
            self.encloses(N, scale*n, scale*n)
            self.encloses(T, scale*t, scale*t)
            self.encloses(b.multi(R, ms), n/(PU*w+t), n/(PL*w+t))
            self.assertGreater(n/(PU*w), n/(PL*w+t))  # dropping the tail would inflate the bound

    def test_old_search(self):
        for R in (1, 2, 3, 4, 8, 16, 32, 64, 128):
            j, best, _ = b.old_best(R)
            lo, hi = [], []
            for m in range(1, R+1):
                n, t, w = exact(R, (0, m))
                lo.append(n/(PU*w+t))
                hi.append(n/(PL*w+t))
                self.encloses(b.old(R, m), lo[-1], hi[-1])
            self.encloses(best, max(lo), max(hi))
            self.assertEqual(j, lo.index(max(lo))+1)
        for R in (2**64, 2**1024):
            j, best, mode = b.old_best(R)
            self.assertEqual(mode, "tangent")
            for z in (1, j-1, j, j+1, R):
                self.assertLessEqual(b.old(R, z).lo, best.hi)

    def test_square(self):
        for R, k, ell in [(3, 2, 1), (8, 2, 2), (12, 3, 3), (32, 4, 5), (128, 2, 42)]:
            value = exact_square(R, k, ell)
            self.encloses(b.square(R, k, ell), value/PU, value/PL)
        self.assertRaises(ValueError, b.square, 8, 3, 3)
        for m in ((0, 1, 1), (0, 4, 3), (1, 2), (0, 9)):
            self.assertRaises(ValueError, b.multi, 8, m)

    def test_published_witness(self):
        rows = list(csv.DictReader((HERE/"results.csv").read_text(encoding="ascii").splitlines()))
        self.assertEqual(tuple(int(r["log2R"]) for r in rows), v.POWERS)
        for r in rows:
            R = 1 << int(r["log2R"])
            k, ell = int(r["multi_k"]), int(r["multi_ell"])
            check = b.multi(R, [i*ell for i in range(k+1)])
            self.assertGreaterEqual(check.lo, F(r["multi_lo"])*b.S)
            self.assertLessEqual(check.hi, F(r["multi_hi"])*b.S)
            if R <= 4096:
                n, t, w = exact(R, tuple(i*ell for i in range(k+1)))
                self.assertLessEqual(F(r["multi_lo"]), n/(PU*w+t))
                self.assertGreaterEqual(F(r["multi_hi"]), n/(PL*w+t))


if __name__ == "__main__":
    unittest.main(verbosity=2)
