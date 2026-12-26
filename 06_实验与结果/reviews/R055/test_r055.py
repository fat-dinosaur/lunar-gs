"""R055 additional checks independent of the odd-half formula and of the continuation."""
import json
from unittest import TestCase
from fractions import Fraction as F

from noisy import HERE, ONE, ZERO, HALF, S, R, I, QUARTER, atom, pt, inflate, root, require
from inputs import tables
from cert import moment
from segments import span, value


def parse(lohi):
    a, b = [F(v)*S for v in lohi]
    require(a.denominator == b.denominator == 1, "display scale")
    return I(int(a), int(b))


def full(r):
    return [HALF-x for x in reversed(r)]+[QUARTER]+r


class Check(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves, _, _ = tables()
        cls.data = json.loads((HERE/"evidence.json").read_bytes())

    def test_forward_all_samples(self):
        # Direct full-axis integration in each of two actual fields.
        for key, seq in self.curves.items():
            m = int(key[0])
            h = int(key.endswith("edge"))
            for (_, node, _), row in zip(seq, self.data["figures"][key], strict=True):
                t = list(map(parse, row["magnitudes"]))
                g = [(-1)**abs(j)*t[abs(j)] for j in range(-m, m+1)]
                y = [(1+w).div(2) for w in g]
                z = [1-w for w in y]
                edges = [(x-u).absolute() for vec in (y, z) for x, u in zip(vec, vec[1:])]
                if not h:
                    edges += [w.absolute() for w in g]
                self.assertTrue(I(min(v.lo for v in edges), min(v.hi for v in edges)).overlaps(parse(row["value"])))
                knots = full([inflate(pt(t), R) for t in node.c])
                for sign in (1, -1):
                    r = knots if sign == 1 else [u-HALF for u in knots]
                    initial = (-1)**m*sign
                    for frame, d in ((y, ZERO), (z, sign*HALF)):
                        for j, v in enumerate(frame, -m):
                            simulated = (1+moment(r, d+j, ONE, initial)[0]).div(2)
                            # Interval evaluation around exact knots and rounded printed moments.
                            self.assertLessEqual((simulated-v).mag(), node.e+S//10**16)

    def test_residual_orientation(self):
        for key, seq in self.curves.items():
            m = int(key[0])
            h = int(key.endswith("edge"))
            for (k, p, _), row in zip(seq, self.data["figures"][key], strict=True):
                b = list(map(parse, row["dual"]))
                alpha = [ONE-sum(b[h:h+k])]+b[h:h+k]
                weights = [ZERO]*(m+1)
                for i, v in enumerate(alpha):
                    if h:
                        weights[i] += v.div(2)
                        weights[i+1] += v.div(2)
                    else:
                        weights[i] += v
                lam = [ZERO]+[ZERO if h < j <= h+k else v for j, v in enumerate(b, 1)]
                def raw(t):
                    return sum((-1)**j*(l*atom(t-j*S)[0]+(l-w)*atom(t-j*S-S//2)[0])
                               for j, (l, w) in enumerate(zip(lam, weights, strict=True)))
                def oracle(t):
                    return (raw(t)-raw(S//2-t)).div(2)
                knots = [q.mid() for q in full(list(map(pt, p.c)))]
                for t in knots:
                    self.assertLess(oracle(t).mag(), S//10**14)
                endpoints = [knots[0]-S]+knots+[knots[-1]+S]
                for idx, (x, y) in enumerate(zip(endpoints, endpoints[1:])):
                    self.assertGreater(((-1)**(idx+m)*oracle((x+y)//2)).lo, 0)

    def test_every_crossing(self):
        for key, path in self.data["continuation"].items():
            h = int(key.endswith("edge"))
            for row in path["crossings"]:
                *x, e = row["center_units"]
                k = row["k"]
                root(x, e, h, k, True)
                # Both branches admit these approximate coordinates, including the released cap.
                for branch in (k, k+1):
                    _, _, _, q, _, a, _ = root(x, e, h, branch)
                    self.assertTrue((q[h+k+1][0]-pt(4*e)).mag() < S//10**16)
                    self.assertTrue((a[k+1][0]-a[0][0]).mag() < S//10**16)
                self.assertGreater(parse(row["derivative_left"]).lo, parse(row["derivative_right"]).hi)

    def test_bad_candidate(self):
        for key, seq in self.curves.items():
            h = int(key.endswith("edge"))
            for k, p, _ in seq:
                c = list(p.c)
                c[-1] -= S//10**8
                with self.assertRaisesRegex(ArithmeticError, "root box"):
                    root(c, p.e, h, k)

    def test_line_edge_cases(self):
        # Parallel lines; a crossing of reversed slopes; an intersection outside the span.
        left = [0, 0, "0", "0", "2", "2"]
        for slope, upper, count in [("2", "2", 2), ("3", "2.5", 3), ("1", "3", 2)]:
            right = [10**30//1024, 0, "0", F(upper)/1024, slope, slope]
            p = span(left, right)
            self.assertEqual(len(p[1]), count)
            worst = max(value(p, t)[1] for t in p[1])
            self.assertTrue(all(value(p, F(t, 102400))[1] <= worst for t in range(101)))
