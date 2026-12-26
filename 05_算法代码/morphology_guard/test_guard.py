"""Independent small oracles use endpoint losses, not solver safety intervals."""

import unittest
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product

from . import check_feasible, contrast, feasible_step, grid_edges, on_grid, protect, rings, verify


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def corners(lo, hi):
    return sorted(set(product(*zip(lo, hi))))


def direct(z, lo, hi, rows, slopes=()):
    """Build halfspaces from *original* absolute errors at every truth corner."""
    n = len(z)
    cells = [{i: 1} for i in range(n)]
    out = set()
    for d in [*cells, *rows]:
        row = tuple(F(d.get(i, 0)) for i in range(n))
        absolute = [dot(row, t) for t in corners(lo, hi)]
        for sign in (1, -1):
            b = min(sign * t + abs(dot(row, z) - t) for t in absolute)
            out.add((tuple(sign * v for v in row), b))
    for i, j, b in slopes:
        for sign in (1, -1):
            out.add((tuple(F(sign * ((k == i) - (k == j))) for k in range(n)), b))
    return out


def accepts(x, inequalities):
    return all(dot(a, x) <= b for a, b in inequalities)


def det(a, b, c):
    return sum(a[i] * (b[j] * c[k] - b[k] * c[j])
               for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)])


def vertices(inequalities, kinks):
    """Enumerate three-plane intersections in R^3, including objective kinks."""
    planes = set(inequalities)
    for i, p in enumerate(kinks):
        planes.add((tuple(F(j == i) for j in range(3)), p))
    for triple in combinations(sorted(planes), 3):
        rows, b = zip(*triple)
        cols = list(zip(*rows))
        denom = det(*cols)
        if denom:
            x = tuple(det(*(cols[:j] + [b] + cols[j + 1:])) / denom for j in range(3))
            if accepts(x, inequalities):
                yield x


def loss(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


class Guard(unittest.TestCase):
    def test_pit_and_hill(self):
        d = contrast([0, 2], [1])
        for sign in (-1, 1):
            z = (2 * sign, 0, 2 * sign)
            p = (sign,) * 3
            t = (sign, -sign, sign)
            other = (sign, -2 * sign, sign)
            lo, hi = [tuple(map(f, t, other)) for f in (min, max)]
            opts = dict(mode="proposal", proposal=p)
            raw = protect(z, lo, hi, **opts)
            self.assertEqual(abs(p[1] - t[1]) - abs(z[1] - t[1]), 1)
            self.assertEqual(raw.x, (sign, 0, sign))
            self.assertFalse(accepts(raw.x, direct(z, lo, hi, [d])))
            self.assertEqual(protect(z, lo, hi, [d], **opts).x, t)
            best = protect(z, lo, hi, [d]).x
            self.assertEqual(best, t)
            self.assertEqual(max(loss(z, v) for v in (t, other)), 4)
            self.assertEqual(max(loss(best, v) for v in (t, other)), 1)

    def test_forced_stasis_and_common_translation(self):
        z, lo, hi = (0, 0, 0), (1, 0, -1), (2, 2, 2)
        edges = grid_edges(1, 3)
        self.assertEqual(loss(protect(z, lo, hi, mode="mobility").x, z), 2)
        locked = protect(z, lo, hi, edges, mode="mobility")
        self.assertEqual(locked.x, z)
        self.assertTrue(verify(locked, z, lo, hi, edges, mode="mobility"))
        for sign in (-1, 1):
            a, b = sorted((sign, 2 * sign))
            p = (sign, 0, 2 * sign)
            shift = protect(z, (a,) * 3, (b,) * 3, edges, mode="proposal", proposal=p)
            self.assertEqual(shift.x, (sign,) * 3)

    def test_grid_and_rounding(self):
        z, lo, hi = (0, 0, 0), (1, 1, 0), (2, 4, 0)
        rows = [{0: 3, 1: -1, 2: -2}]
        result = protect(z, lo, hi, rows, mode="mobility")
        self.assertEqual(result.x, (F(2, 3), 2, 0))
        self.assertEqual(loss(result.x, z), F(8, 3))
        limits = direct(z, lo, hi, rows)
        self.assertEqual([x for x in product(range(3), repeat=3) if accepts(x, limits)], [z])
        with self.assertRaises(ValueError):
            check_feasible(tuple(map(round, result.x)), z, lo, hi, rows)
        self.assertEqual(on_grid(result.x, z, lo, hi, rows), z)
        self.assertEqual(on_grid(result.x, z, lo, hi, rows, unit=F(1, 3)), result.x)
        self.assertEqual(on_grid(result.x, z, lo, hi, rows, unit=F(1, 2)), (F(1, 2), F(3, 2), 0))
        self.assertEqual(on_grid(z, z, lo, hi, rows), z)

    def test_endpoint_oracle(self):
        # Exhaustive small integer actions vs direct corner inequalities.
        rows = [contrast([1], [0])]
        for a, b in product([(-2, -1), (-1, 1), (1, 2), (1, 1)], repeat=2):
            for z in [(0, 0), (-1, 1), (1, 0)]:
                lo, hi = zip(a, b)
                inequalities = direct(z, lo, hi, rows)
                for x in product(range(-3, 4), repeat=2):
                    try:
                        valid = check_feasible(x, z, lo, hi, rows)
                    except ValueError:
                        valid = False
                    self.assertEqual(valid, accepts(x, inequalities), (z, a, b, x))

    def test_vertex_oracle(self):
        # Feasible set and cost are evaluated independently of LP construction.
        row = contrast([0, 2], [1])
        edges = grid_edges(1, 3)
        cases = [
            ((2, 0, 2), (1, -2, 1), (1, -1, 1), (1, 1, 1), [row], []),
            ((0, 0, 0), (1, 1, 0), (2, 4, 0), (2, 1, -1), [{0: 3, 1: -1, 2: -2}], []),
            ((0, 0, 0), (1, 1, 1), (2, 2, 2), (0, 1, 2), edges, []),
            ((2, 1, -1), (-1, 2, 3), (1, 6, 5), (-4, 5, 2), [row, *edges],
             [(0, 1, 2), (1, 2, 2)]),
            ((1, 0, 1), (2, 3, -3), (3, 4, 0), (4, 1, 0), [row, {1: -2, 2: 1}],
             [(0, 1, 1), (1, 2, 2)]),
            ((0, 0, 0), (1, 2, -4), (3, 3, -2), (1, -2, 3), [row, {0: 1, 2: 1}],
             [(1, 2, F(3, 2))]),
        ]
        for z, lo, hi, p, rows, slopes in cases:
            conditions = direct(z, lo, hi, rows, slopes)
            midpoint = [F(a + b, 2) for a, b in zip(lo, hi)]
            for mode, kinks, cost in [
                ("mae", midpoint, lambda x: max(loss(x, t) for t in corners(lo, hi))),
                ("proposal", p, lambda x: loss(x, p)),
                ("mobility", z, lambda x: -loss(x, z)),
            ]:
                kwargs = {"mode": mode, "slopes": slopes}
                if mode == "proposal":
                    kwargs["proposal"] = p
                result = protect(z, lo, hi, rows, **kwargs)
                self.assertTrue(accepts(result.x, conditions))
                self.assertEqual(cost(result.x), min(map(cost, vertices(conditions, kinks))))
                self.assertTrue(verify(result, z, lo, hi, rows, **kwargs))

    def test_no_tolerance_or_silent_fallback(self):
        args = ((2, 0, 2), (1, -2, 1), (1, -1, 1), [contrast([0, 2], [1])])
        result = protect(*args)
        with self.assertRaises(ValueError):
            check_feasible((1, -1 + F(1, 10**50), 1), *args)
        with self.assertRaises(ValueError):
            verify(replace(result, dual=(0,)), *args)
        with self.assertRaises(ValueError):
            verify(replace(result, x=args[0]), *args)
        with self.assertRaises(RuntimeError):
            protect(*args, pivot_limit=0)
        with self.assertRaises(ValueError):
            verify(result, *args, mode="mobility")

    def test_ray_is_feasible_but_may_stop_too_early(self):
        args = ((2, 0, 2), (1, -2, 1), (1, -1, 1), [contrast([0, 2], [1])])
        x = feasible_step(*args)
        self.assertEqual(x, args[0])
        self.assertTrue(check_feasible(x, *args))
        self.assertNotEqual(x, protect(*args).x)
        z = (0, 0)
        args = (z, (1, 2), (1, 2), grid_edges(1, 2))
        y = feasible_step(*args, mode="proposal", proposal=(0, 3))
        self.assertEqual(y, (0, 2))
        self.assertTrue(check_feasible(y, *args))

    def test_edge_stress(self):
        n = 33
        z = [0] * (n * n)
        truth = [1 + i % 2 for i in range(n * n)]
        edges = grid_edges(n, n)
        result = protect(z, truth, truth, edges, pivot_limit=0)
        self.assertEqual(result.x, tuple(truth))
        self.assertEqual(result.pivots, 0)
        proposal = [0 if i % 2 == 0 else 3 for i in range(n * n)]
        steps = feasible_step(z, truth, truth, edges, proposal=proposal, mode="proposal")
        self.assertTrue(check_feasible(steps, z, truth, truth, edges))
        self.assertEqual(steps, tuple(2 * (i % 2) for i in range(n * n)))

    def test_correlated_and_unlisted_forms(self):
        # A diagonal truth segment admits changes rejected by the enclosing box.
        z, x, rows = (-1, -1), (-1, 0), grid_edges(1, 2)
        with self.assertRaises(ValueError):
            check_feasible(x, z, (0, 1), (2, 3), rows)
        for t in ((0, 1), (1, 2), (2, 3)):
            self.assertTrue(check_feasible(x, z, t, t, rows))
        # Every adjacent contrast protected, but a long contrast is harmed.
        z, t, x = (0, 0, 0), (1, 2, 1), (1, 1, 0)
        self.assertTrue(check_feasible(x, z, t, t, grid_edges(1, 3)))
        with self.assertRaises(ValueError):
            check_feasible(x, z, t, t, [{0: -1, 2: 1}])

    def test_invalid_inputs(self):
        for args in [([], [], []), ([0], [1], [0]), ([0], [0, 1], [2])]:
            with self.assertRaises(ValueError):
                protect(*args)
        for value in [True, 0.1, float("nan"), float("inf")]:
            with self.assertRaises(TypeError):
                protect([value], [0], [1])
        with self.assertRaises(IndexError):
            protect([0], [0], [1], [{1: 1}])
        with self.assertRaises(ValueError):
            protect([0, 2], [0, 0], [1, 1], slopes=[(0, 1, 1)])
        with self.assertRaises(ValueError):
            protect([0], [0], [1], mode="proposal")
        with self.assertRaises(ValueError):
            protect([0], [0], [1], proposal=[1])
        with self.assertRaises(ValueError):
            protect([0], [0], [1], mode="silent")
        with self.assertRaises(ValueError):
            on_grid([1], [F(1, 2)], [1], [2])
        with self.assertRaises(ValueError):
            rings(3, 3, (1, 1))
        with self.assertRaises(ValueError):
            contrast([], [0])

    def test_overlapping_masks(self):
        self.assertEqual(contrast([0, 1], [1, 2]), {0: F(1, 2), 2: F(-1, 2)})
        self.assertEqual(contrast([0, 0, 1], [0, 1, 0]), {})
        self.assertEqual(len(grid_edges(33, 33)), 2112)
        self.assertNotIn({2: -1, 3: 1}, grid_edges(2, 3))
        for metric, inside in (("euclidean", 5), ("floor_euclidean", 9), ("chebyshev", 9)):
            row = rings(7, 7, (3, 3), (1, 2, 3), metric)
            self.assertEqual(sum(v < 0 for v in row.values()), inside)
            self.assertEqual(sum(row.values()), 0)
        row = rings(5, 5, (0, 0), (0, 1, 1))
        self.assertEqual(row, {0: -1, 1: F(1, 2), 5: F(1, 2)})


if __name__ == "__main__":
    unittest.main()
