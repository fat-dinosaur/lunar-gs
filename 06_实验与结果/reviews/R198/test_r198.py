"""Independent arithmetic smoke tests. Floating-point probes are not certificates."""
import json
import math
from fractions import Fraction
import unittest

import calibration
import certify

I, HERE = certify.I, certify.HERE
s, v = [tuple(float(x.a) for x in z) for z in (certify.S, certify.V)]
M = math.hypot(63, 77)
d = (63*s[1]-77*s[2])/M
R = math.exp(-.5)/16


def lamp(y):
    h = math.sqrt(1-y*y-d*d)
    return y, (63*d+77*h)/M, (63*h-77*d)/M


def f(j, p):
    def inc(k):
        return k[2]-sum(x*y for x, y in zip(k, p))
    i = inc(j)
    return i/math.hypot(1, *p), i/(i+inc(v))


def ratios(t, p):
    return [b/a for a, b in zip(f(s, p), f(t, p))]


class Audit(unittest.TestCase):
    def test_archive(self):
        for method, name in ((certify.certify, "bounds"), (calibration.result, "calibration")):
            raw = (HERE / (name+".json")).read_text(encoding="utf8")
            self.assertEqual(json.dumps(method(), sort_keys=True, indent=2, allow_nan=False)+"\n", raw)

    def test_endpoints(self):
        for a, b in [(-13, 11), (1, 3), (0, 17), (19, 31)]:
            x = I(a)/b
            for y, ref in [(x, Fraction(a, b)), (-x, -Fraction(a, b)),
                           (x.sq(), Fraction(a*a, b*b)), (x*(1-x), Fraction(a*(b-a), b*b))]:
                self.assertLessEqual(Fraction(y.a), ref)
                self.assertGreaterEqual(Fraction(y.b), ref)
        with self.assertRaises(ArithmeticError):
            I(1)/I(-1, 2)
        with self.assertRaises(TypeError):
            I(0.3)

    def test_distance(self):
        # Log-difference intervals with integer endpoints. For integer exposure
        # radius, the optimizing gain difference is on the half-unit grid.
        for low, high in [([-7, 0, 2], [-5, 0, 3]), ([4, 6], [9, 7]),
                          ([-4, -5], [-1, -4]), ([-2, -7], [3, 0])]:
            m, n = max(low), min(high)
            for delta in (0, 1, 2, 8):
                exact = max(0, (m-n)/4, (m-2*delta)/2, (-n-2*delta)/2)
                best = math.inf
                for k in range(-4*delta, 4*delta+1):
                    residual = []
                    for left, right in zip(low, high):
                        residual.append(min(abs(j-k)/2 for j in range(2*left, 2*right+1)))
                    best = min(best, max(residual)/2)
                self.assertEqual(best, exact)

    def test_adaptive_witness(self):
        # The first target is fixed. Two different positive quadratures integrate
        # the two lights. Both candidate pairs are fixed before integration.
        for y in [-s[0], s[0]]+[-.816+.0255*k for k in range(65)]:
            t = lamp(y)
            L, LS = ratios(t, (0, 0))
            center = math.log(LS/L)/2
            rows = []
            for i in range(48):
                theta = math.pi*i/24
                p = (R*math.cos(theta), R*math.sin(theta))
                cur = ratios(t, p)[1]
                target = cur*math.exp(-center)
                lam = 0 if L == LS else max(0, min(1, (target-L)/(LS-L)))
                flat = L+(LS-L)*lam
                r = math.log(target/flat)
                H = 1+.65*math.cos(3*theta)
                first = [H*math.exp(a*r/4) for a in (1, -1)]
                coeff0 = (first[0]*(1-lam)/f(s, (0, 0))[0], first[0]*lam/f(s, (0, 0))[1])
                coeff1 = (0, first[1]/f(s, p)[1])
                def render(coeff, j, u):
                    return sum(a*b for a, b in zip(coeff, f(j, u)))
                rows.append((H, render(coeff0, s, (0, 0)), render(coeff1, s, p),
                             render(coeff0, t, (0, 0)), render(coeff1, t, p)*math.exp(-center)))
                self.assertLess(abs(r), .038845)
            def logsum(k):
                return math.log(sum((1+i%5 if k < 3 else 1+i%7)*row[k] for i, row in enumerate(rows)))
            self.assertLess(max(abs(logsum(i)-logsum(0)) for i in (1, 2)), .01)
            self.assertLess(abs(logsum(3)-logsum(4)), .02)

    def test_contact(self):
        # Independent binary-float check at the actual point, including the
        # least favorable gain and error signs.
        rec = calibration.exact()
        t = lamp(float(rec["root_design"]["east"][0]))
        p = [float(x[0]) for x in rec["root_design"]["slope"]]
        self.assertAlmostEqual(math.hypot(*p), R, places=10)
        for ratio in ratios(t, p):
            self.assertAlmostEqual(ratio, 1, places=10)
        delta = float(rec["critical_delta"][0])
        low = min(map(math.log, ratios(t, p))) - delta - .02
        high = max(map(math.log, ratios(t, (0, 0)))) + delta + .02
        self.assertAlmostEqual(low, high, places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
