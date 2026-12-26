"""Offline properties. Exact checks use rational arithmetic except where noted."""
from fractions import Fraction as Q
from itertools import product
import unittest
from verify import C, DENOM, DIRECTIONS, PREC, factor, field, coefficients, vector, mp


def slope(img, i, j):
    return ((img[i+1, j]-img[i-1, j])*Q(1, 2),
            (img[i, j+1]-img[i, j-1])*Q(1, 2))


def sign(i):
    return 1-2*(i % 2)


def value(i, j, t=0):
    p, r = sign(i), sign(j)
    return -i*p-j*r+p*r+t*(3*p+4*r)*Q(1, 5)


def mixed(data, i, j):
    return data[i, j]+data[i+1, j+1]-data[i+1, j]-data[i, j+1]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


class ProofChecks(unittest.TestCase):
    def test_parity_windows(self):
        # Different sizes and origins, all subwindows share one template.
        for x, y in ((0, 0), (7, -6), (-9, 13)):
            for m, n in product(range(2, 10), repeat=2):
                cross = Q(sum(sign(i+j) for i in range(x, x+m) for j in range(y, y+n)), m*n)
                self.assertLessEqual((1+abs(cross))/(1-abs(cross)), Q(5, 4))
                if m*n % 2 == 0:
                    self.assertEqual(cross, 0)
        # Degenerate one-point reading has rank one.
        self.assertEqual(1-sign(8)**2, 0)

    def test_flow_and_exposure(self):
        for t in (Q(-1, 8), 0, Q(1, 65536), Q(1, 8)):
            img = {(i, j): value(i, j, t) for i, j in product(range(-5, 7), repeat=2)}
            for i, j in product(range(-4, 6), repeat=2):
                p, r = sign(i), sign(j)
                g = slope(img, i, j)
                self.assertEqual(g, (p, r))
                self.assertEqual(img[i, j]-value(i, j), t*dot(g, (Q(3, 5), Q(4, 5))))
                self.assertEqual(mixed(img, i, j), 4*p*r)
                for a, b, c in DIRECTIONS:
                    # Independently form the rotation by its cosine and sine.
                    co, si = Q(3*a+4*b, 5*c), Q(4*a-3*b, 5*c)
                    h = (p*co+r*si, r*co-p*si)
                    self.assertEqual(dot(h, h), 2)
                    self.assertEqual(dot(h, (Q(a, c), Q(b, c))), Q(3*p+4*r, 5))

    def test_single_parity_paths(self):
        # Two crossing physical lines, but horizontal/vertical data endpoints never coincide.
        w = [(0, 0), (2, 0), (4, 0), (0, 2), (0, 4), (6, 8)]
        ys = {p: sign(k) for k, p in enumerate(w)}
        for axis in (0, 1):
            dx, dy = int(axis == 0), int(axis == 1)
            for i, j in sorted(w):
                y0 = ys.setdefault((i-dx, j-dy), 0)
                self.assertNotIn((i+dx, j+dy), ys)
                ys[i+dx, j+dy] = y0+2*(ys[i, j] if dx else 1)
        zs = {p: y+(y*Q(1, 8) if p in w else 0) for p, y in ys.items()}
        for p in w:
            self.assertEqual(slope(ys, *p), (ys[p], 1))
            self.assertEqual(slope(zs, *p), slope(ys, *p))

    def test_uniform_majorants(self):
        self.assertLessEqual((Q(1, 4)**2)/(6*(1-Q(1, 4)**2)), Q(1, 90))
        self.assertLess(Q(90, 89)**18, 2)
        self.assertLess((10+Q(17, 8))*Q(8, 3), 33)
        self.assertLess(Q(8, 3)*sum(33**j for j in range(16)), C)
        self.assertEqual(DENOM, 4*20*160*C*C)
        self.assertLess(2*Q(18, 10)**2, 3**2)

    def test_confluent_endpoint(self):
        with mp.workdps(PREC):
            # At t=0 the interpolation matrix still represents all four jets per cluster.
            p = factor(0)
            for (n, r), poly in p.items():
                def g(x):
                    return mp.fsum(p*x**j for j, p in enumerate(poly))*mp.sinc(x/10)**18
                for k in (-1, 0, 1, 2):
                    for order in range(4):
                        expected = int(n == k and order == r)
                        self.assertLess(abs(mp.diff(g, mp.mpf(k), order)-expected), mp.mpf("1e-95"))

    def test_antipodal_worlds_differ(self):
        with mp.workdps(PREC):
            t = mp.mpf(1)/8
            a, b = vector((3, 4, 5)), vector((-3, -4, 5))
            first, second = coefficients(t, a), coefficients(t, b)
            for tau in (0, t):
                one, two = field(first, tau, a), field(second, tau, b)
                for p in one:
                    self.assertLess(abs(one[p][0, 0]-two[p][0, 0]), mp.mpf("1e-90"))
                    self.assertLess(abs(one[p][1, 0]+two[p][1, 0]), mp.mpf("1e-90"))
                    self.assertLess(abs(one[p][0, 1]+two[p][0, 1]), mp.mpf("1e-90"))
                    self.assertGreater(abs(one[p][1, 0]-two[p][1, 0]), 1)


if __name__ == "__main__":
    unittest.main()
