"""Independent exact checks. No external data or numerical optimizers."""

from fractions import Fraction as F
from itertools import product
from random import Random
import unittest
from shift import track, combine, Flip


def clip(poly, f):
    # Retain the half plane f>=0.
    out = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        v, w = f(p), f(q)
        if v >= 0:
            out.append(p)
        if v * w < 0:
            out.append(tuple(x + v * (y - x) / (v - w) for x, y in zip(p, q)))
    return out


def pieces(polys, f):
    out = []
    for poly in polys:
        vals = [f(p) for p in poly]
        if min(vals) < 0 < max(vals):
            out.append(clip(poly, f))
            out.append(clip(poly, lambda z: -f(z)))
        else:
            out.append(poly)
    return out


def oracle(a, b, y, x, w, C, S, edges, r):
    """Split a fixed square into sign cells and cost cones. Work on raw data."""
    data = []
    for i in range(len(w)):
        if not w[i] or (edges is not None and not edges[i]):
            continue
        if edges is None:
            data.append((a[i] - y[i], b[i] - y[i], C, S * x[i], w[i]))
        else:
            dy = y[i + 1] - y[i]
            data.append(
                (a[i + 1] - a[i] - dy, b[i + 1] - b[i] - dy, 0, S * (x[i + 1] - x[i]), w[i])
            )
    total = sum(t[-1] for t in data)

    def loss(z):
        u, v = z
        return sum(
            t * (abs(bb - c * u - s * v) - abs(aa - c * u - s * v)) for aa, bb, c, s, t in data
        ) / F(total)

    nominal = loss((0, 0))
    square = [(-r, -r), (r, -r), (r, r), (-r, r)]
    polys = [square]
    for aa, bb, c, s, _ in data:
        for d in (aa, bb):
            polys = pieces(polys, lambda z: d - c * z[0] - s * z[1])
    vals = [loss(p) for poly in polys for p in poly]
    low, high = min(vals), max(vals)
    if nominal == 0:
        return low, nominal, high, F(0), None
    polys = pieces(polys, lambda z: z[0] + z[1])
    polys = pieces(polys, lambda z: z[0] - z[1])
    sign = 1 if nominal < 0 else -1
    tie = []
    rev = []
    for poly in polys:
        bad = clip(poly, lambda p: sign * loss(p))
        if not bad:
            continue
        cost = min(max(abs(u), abs(v)) for u, v in bad)
        tie.append(cost)
        if any(sign * loss(p) > 0 for p in poly):
            rev.append(cost)
    return low, nominal, high, min(tie, default=None), min(rev, default=None)


def aggregate_oracle(trials):
    """Offset-only independent check, product of endpoint choices, no bisection.
    All examples have unit C, equal track and point weights. Inputs are integers.
    """

    def diff(row, c):
        return sum(abs(b - c) - abs(a - c) for a, b in row) / F(len(row))

    nominal = sum(diff(row, 0) for row in trials)
    if not nominal:
        return Flip(F(0), None)
    sign = 1 if nominal < 0 else -1
    roots = {abs(z) for row in trials for pair in row for z in pair} | {0}
    cuts = sorted(roots)
    tie = []
    reverse = []
    for l, h in zip(cuts, cuts[1:]):
        options = []
        for row in trials:
            points = [(s * l, s * h) for s in (-1, 1)]
            points += [(v, v) for pair in row for v in pair if abs(v) <= l]
            options.append([(sign * diff(row, u), sign * diff(row, v)) for u, v in points])
        for group in product(*options):
            a, b = map(sum, zip(*group))
            if max(a, b) < 0:
                continue
            root = F(l) if a >= 0 else l - (h - l) * a / (b - a)
            tie.append(root)
            if max(a, b) > 0:
                reverse.append(root)
    return Flip(min(tie, default=None), min(reverse, default=None))


class Exact(unittest.TestCase):
    def test_intermediate_plateau(self):
        t = track([0, 2], [1, 3], [0, 0], [0, 1])
        self.assertEqual(t.critical(), Flip(1, 2))
        self.assertEqual(t.bounds(1.5).lower, 0)
        self.assertEqual(t.bounds(2).lower, 0)
        self.assertLess(t.bounds("2.000000000000001").lower, 0)
        self.assertEqual(t.bounds(None).lower, -1)

    def test_inner_dip(self):
        t = track([0, 2, 3], [1, 1, 4], [0] * 3, [-1, 0, 1], C=2, S="1/4")
        self.assertEqual(t.score(), F(1, 3))
        self.assertEqual(t.bounds().lower, -F(1, 3))
        self.assertEqual(t.critical(), Flip(F(2, 9), F(2, 9)))
        self.assertTrue(all(t.score(2 * x, F(y, 4)) > 0 for x, y in product((-1, 1), repeat=2)))

    def test_refit(self):
        a, b, y, x = [0, 1, 0], [1] * 3, [0] * 3, [-1, 0, 1]
        t = track(a, b, y, x, C=1, S=1)
        self.assertEqual(t.critical(), Flip(F(1, 2), F(1, 2)))
        self.assertEqual(t.score(), F(2, 3))
        self.assertEqual(t.separate_fit().difference, -F(1, 3))
        e = track(a, b, y, x, C=1, S=1, edges=[True, True])
        self.assertEqual(e.critical(), Flip(1, None))
        self.assertEqual(e.score(123, 0), -1)
        self.assertEqual(e.bounds(None).upper, 0)
        self.assertEqual(e.bounds().argmin[0].c, 0)

    def test_unbounded_and_degenerate(self):
        for kind in (None, [True, True]):
            t = track([0] * 3, [0] * 3, [1, 2, 4], [1] * 3, C=0, S=1, edges=kind)
            self.assertEqual(t.critical(), Flip(0, None))
            self.assertEqual(t.bounds(None).upper, 0)
        frozen = track([1], [3], [0], [7], C=0, S=0)
        self.assertEqual(frozen.critical(), Flip(None, None))
        self.assertEqual(frozen.bounds(None).lower, 2)
        t = track([0], [1], [0], [0], C=0, S=2)
        self.assertEqual(t.critical(), Flip(None, None))
        edge = track([0, 0, 0], [0, 2, 4], [0] * 3, [3, 2, 1], C=0, S=2, edges=[True, True])
        self.assertEqual(edge.critical(), Flip(F(1, 2), F(1, 2)))
        self.assertEqual(edge.bounds().lower, -2)

    def test_gaps_and_nonuniform_weights(self):
        a, b, y, x = [0, 0, 10, 10], [0, 1, 1, 0], [0] * 4, [0, 1, 3, 4]
        t = track(a, b, y, x, edges=[True, False, True], weights=[1, 100, 3], C=1, S=1)
        self.assertEqual(t.n, 2)
        self.assertEqual(t.score(), 1)
        self.assertEqual(t.score(500, -1), -F(1, 2))
        self.assertEqual(t.critical(), Flip(F(2, 3), F(2, 3)))
        bridge = track(a, b, y, x, edges=[True] * 3)
        self.assertLess(bridge.score(), 0)
        self.assertEqual(
            t.score(4, 1), track(a, b, y, x, edges=[True] * 3, weights=[3, 0, 9]).score(0, 1)
        )

    def test_invalid(self):
        args = ([0, 0], [0, 0], [0, 0], [0, 1])
        for opts in [
            dict(weights=[0, 0]),
            dict(weights=[-1, 2]),
            dict(edges=[0]),
            dict(edges=[]),
            dict(edges=[False]),
            dict(C=-1),
            dict(S=float("inf")),
            dict(edges=[True], weights=[1, 1]),
            dict(weights=[1]),
        ]:
            with self.assertRaises(ValueError):
                track(*args, **opts)
        with self.assertRaises(ValueError):
            track([float("nan"), 0], *args[1:])
        with self.assertRaises(ValueError):
            track([], [], [], [])
        with self.assertRaises(ValueError):
            track([1], *args[1:])
        with self.assertRaises(ValueError):
            track(*args).bounds(-1)
        with self.assertRaises(ValueError):
            combine([track(*args), track(*args, edges=[True])])
        with self.assertRaises(ValueError):
            combine([track(*args)] * 2, weights=[0, 1])
        with self.assertRaises(ValueError):
            combine([])

    def test_passages(self):
        t = track([0], [2], [0], [0])
        u = track([0], [-4], [0], [0])
        study = combine([t, u])
        self.assertEqual(study.critical(), Flip(F(3, 2), F(3, 2)))
        self.assertEqual(study.score(study.bounds(2).argmin), -1)
        self.assertEqual(combine([t, u], weights=[3, 1]).critical(), Flip(F(5, 4), F(5, 4)))
        # A single common c for both tracks cannot attain the independent lower bound.
        self.assertEqual(min(t.score(i) + u.score(i) for i in range(-2, 3)), 2)

    def test_unbounded_isolation(self):
        # Equal weighted means alone do not protect an absolute comparison.
        t = track([1, -1], [-1, 1], [0, 0], [-1, 1], C=1, S=1)
        self.assertEqual((t.bounds(None).lower, t.bounds(None).upper), (-2, 2))
        # Repeated x groups can have equal means yet differ in spread.
        g = track([0, 0], [-1, 1], [0, 0], [2, 2], C=1, S=1)
        self.assertEqual((g.bounds(None).lower, g.bounds(None).upper), (0, 1))
        # With distinct x and unbounded c,s, every nonidentical pair can flip.
        for a, b in product(product((-1, 0, 1), repeat=3), repeat=2):
            z = track(a, b, [0, 0, 0], [-3, 0, 7], C=2, S=1, weights=[3, 1, 2]).bounds(None)
            self.assertEqual(z.lower < 0 < z.upper, a != b)

    def test_two_free_directions(self):
        # At x = +/-1, the two corrections have L1 budget 2*r when C=S=1.
        # The best strategy spends it on the highest weight until saturated.
        p = track([0, 0], [1, -3], [0, 0], [-1, 1], C=1, S=1, weights=[2, 1])
        # Loss reduction is (4*min(2r,1)+2*max(2r-1,0))/3 until 2r=4.
        self.assertEqual(p.critical(), Flip(F(3, 4), F(3, 4)))
        q = track([0, 0], [-2, 2], [0, 0], [-1, 1], C=1, S=1)
        study = combine([p, q])
        # (3-4r)/3 + 2-2r = 0.
        self.assertEqual(study.critical(), Flip(F(9, 10), F(9, 10)))
        point = study.bounds(F(9, 10))
        self.assertEqual(study.score(point.argmin), 0)
        # A change of x units, with inverse slope scale, preserves the box.
        t = track([0, 0], [1, -3], [0, 0], [-1000, 1000], C=1, S="0.001", weights=[2, 1])
        self.assertEqual(t.critical(), p.critical())

    def test_independent_polygons(self):
        rng = Random(521701)
        for idx in range(96):
            n = rng.randrange(2, 7)
            a, b, y = ([rng.randrange(-6, 7) for _ in range(n)] for _ in range(3))
            x = sorted([rng.randrange(-5, 6) for _ in range(n)], reverse=bool(idx % 2))
            C, S = rng.randrange(3), rng.randrange(4)
            edges = None if idx % 3 else [True] + [bool(rng.randrange(2)) for _ in range(n - 2)]
            w = [rng.randrange(4) for _ in range(n if edges is None else n - 1)]
            w[0] += 1
            opts = dict(C=C, S=S, edges=edges, weights=w)
            t = track(a, b, y, x, **opts)
            r = F(rng.randrange(1, 31), 7)
            v = t.bounds(r)
            o = oracle(a, b, y, x, w, C, S, edges, r)
            self.assertEqual((v.lower, v.nominal, v.upper), o[:3], idx)
            for z, goal in [(v.argmin[0], v.lower), (v.argmax[0], v.upper)]:
                self.assertEqual(t.score(*z), goal)
                self.assertTrue(abs(z.c) <= r * C and abs(z.s) <= r * S)
            # Integer data guarantee every vertex in one of the four cones
            # lies within 512: |intercept|<=24, |coefficient|<=30, but edge
            # rows have no offset and point rows have intercept <=12 and |q|<=15.
            ref = oracle(a, b, y, x, w, C, S, edges, F(512))
            self.assertEqual(t.critical(), Flip(*ref[3:]), idx)
            self.assertEqual((t.bounds(None).lower, t.bounds(None).upper), (ref[0], ref[2]))
            swapped = track(b, a, y, x, **opts)
            self.assertEqual(swapped.bounds(r).upper, -v.lower)
            self.assertEqual(swapped.critical(), t.critical())
            refit = t.separate_fit(r)
            self.assertTrue(v.lower <= refit.difference <= v.upper)
            rescaled = track(a, b, y, x, **{**opts, "weights": [wi * 9 for wi in w]})
            self.assertEqual(rescaled.bounds(r), v)

    def test_exact_product(self):
        rng = Random(521702)
        for idx in range(32):
            trials = [
                [(rng.randrange(-4, 5), rng.randrange(-4, 5)) for _ in range(2)] for _ in range(3)
            ]
            rows = [track(*zip(*row), [0, 0], [0, 1]) for row in trials]
            self.assertEqual(combine(rows).critical(), aggregate_oracle(trials), idx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
