"""Independent tests with no private or sealed inputs."""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, product
import json
import math
from pathlib import Path
from random import Random
import sys
import unittest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jackson_channel import channel_pressure, channel_summary, frame_pressure, outward
from jackson_channel.artificial import manufactured, SEED
from jackson_channel.inputs import CONTRASTS, Edge, METHODS
from jackson_channel.optimize import curves, extremum, linear_max, restrict


def value(terms, x, cap):
    def term(e):
        d = x[e.j]-x[e.i]
        return e.weight*(min(cap, abs(e.b-d))-min(cap, abs(e.a-d)))
    return sum(map(term, terms))


def feasible(u, x):
    return all(x[j]-x[i] <= u[i][j] for i in range(5) for j in range(5))


class Small(unittest.TestCase):
    def test_linear_bound(self):
        rng = Random(SEED)
        grid = list(product(range(-2, 3), repeat=5))
        for n in range(32):
            base = rng.choice(grid)
            u = tuple(tuple(0 if i == j else 4 for j in range(5)) for i in range(5))
            for _ in range(8):
                i, j = rng.sample(range(5), 2)
                u = restrict(u, i, j, rng.randint(base[j]-base[i], 4))
            g = [rng.randint(-4, 4) if n % 3 else 0 for _ in range(4)]
            g += [-sum(g)]
            p = linear_max(u, g)
            self.assertTrue(feasible(u, p))
            def dot(x):
                return sum(a*b for a, b in zip(g, x))
            self.assertEqual(dot(p), max(dot(x) for x in grid if feasible(u, x)))

    def test_integral_vertices(self):
        rng = Random(SEED+1)
        grid = [x for x in product(range(-2, 3), repeat=5) if min(x) == -2]
        unfinished = 0
        for trial in range(64):
            cap = rng.randint(1, 7)
            terms = []
            for _ in range(rng.randint(4, 17)):
                i, j = sorted(rng.sample(range(5), 2))
                terms.append(Edge(1, trial, i, j, rng.randint(1, 4),
                                  rng.randint(-8, 8), rng.randint(-8, 8)))
            brute = [value(terms, x, cap) for x in grid]
            fs = curves(terms, cap)
            for sign in (-1, 1):
                exact = max(brute) if sign == 1 else -min(brute)
                for budget in (0, 2, 4096):
                    bound, best, p, steps = extremum(fs, 2, sign, 0, budget)
                    self.assertLessEqual(steps, budget)
                    self.assertTrue(max(map(abs, p)) <= 2)
                    self.assertEqual(best, sign*value(terms, p, cap))
                    self.assertLessEqual(best, exact)
                    self.assertGreaterEqual(bound, exact)
                    if budget == 4096:
                        self.assertEqual((bound, best), (exact, exact))
                    elif bound > best:
                        unfinished += 1
        self.assertGreater(unfinished, 0)

    def test_shared_and_orientation(self):
        pair = [Edge(1, 1, 0, 1, 1, 2, 0), Edge(2, 1, 0, 1, 1, -2, 0)]
        # Each independent difference can score -2. One shared difference cannot.
        for es in (pair, [Edge(e.orbit, 1, 1, 0, 1, -e.b, -e.a) for e in pair]):
            low = extremum(curves(es, 10), 1, -1, 0, 100)
            self.assertEqual(low[:2], (0, 0))
        # Any common translation disappears.
        self.assertEqual(value(pair, [1, 2], 10), value(pair, [101, 102], 10))
        triangle = [Edge(1, 1, i, j, 1, 5*(j-i), 0) for i, j in combinations(range(3), 2)]
        self.assertEqual(extremum(curves(triangle, 20), 2, -1, 0, 100)[0], -4)
        swapped = [e._replace(a=e.b, b=e.a) for e in triangle]
        self.assertEqual(extremum(curves(swapped, 20), 2, 1, 0, 100)[0], -4)

    def test_bad_frame_cartesian(self):
        rng = Random(SEED+2)
        terms = []
        alternatives = []
        for orbit in (2, 7):
            frames, original = [], []
            for record in (10, 12):
                z, y = [[rng.choice(range(-3, 4)) for _ in range(3)] for _ in range(2)]
                part = [Edge(orbit, record, i, j, 1, z[j]-z[i], y[j]-y[i])
                        for i, j in combinations(range(3), 2)]
                terms.extend(part)
                frames.append([value(part, x, 5) for x in product(range(-3, 4), repeat=3)])
                original.append(value(part, [0]*3, 5))
            alternatives.append([sum(original)]+[v+original[1-k]
                                                  for k, f in enumerate(frames) for v in f])
        all_values = list(map(sum, product(*alternatives)))
        _, info = frame_pressure(terms, 1, 12, (2, 7))
        self.assertEqual(info["witnessed_m"], [min(all_values)/12, max(all_values)/12])
        reversed_terms = [e._replace(a=e.b, b=e.a) for e in terms]
        _, rev = frame_pressure(reversed_terms, 1, 12, (2, 7))
        self.assertEqual(info["records"][::-1], rev["records"])
        self.assertEqual(info["outer_m"][::-1], [-v for v in rev["outer_m"]])

    def test_rounding_and_truncation(self):
        for v in (Fraction(1, 3), Fraction(-5, 11), Fraction(1, 2**1140)):
            self.assertLessEqual(outward(v, -1), v)
            self.assertGreaterEqual(outward(v, 1), v)
        # A capped residual outside 5 m at zero can become active after a shift.
        es = [Edge(1, 1, 0, 1, 1, 62, 100)]
        info = channel_pressure(es, 10, 1, 0)
        self.assertEqual(info["0.5"]["outer_m"], [0., 0.])
        self.assertEqual(info["1"]["witnessed_m"], [-.8, 0.])


def replay(rows, refs, info, selection=None, align=None, bias=None):
    """Directly subtract two service losses using the published endpoint actions."""
    mask = info["mask"]
    b, a = (METHODS.index(info[k]) for k in ("comparator", "candidate"))
    loss_b, loss_a = [], []
    for row in rows:
        orbit = row["binding"]["position"]["orbit"]
        spots = {s["key"]: s for s in row["spots"]}
        for edge in row["same_edges"]:
            p, q = (spots[edge[k]] for k in ("key_a", "key_b"))
            w = 1/edge["inv_weight"]
            if not all(s[mask]["disc_full"] and refs[s["key"]] is not None for s in (p, q)):
                loss_b.append(5*w)
                loss_a.append(5*w)
                continue
            def diff(k):
                return q[mask]["disc_m"][k]-p[mask]["disc_m"][k]
            dy = (refs[q["key"]]-refs[p["key"]])/1000
            if selection and selection[orbit] == p["record"]:
                dy = diff(align)
            if bias:
                dy += bias[q["spot"]-1]-bias[p["spot"]-1]
            loss_b.append(w*min(5, abs(diff(b)-dy)))
            loss_a.append(w*min(5, abs(diff(a)-dy)))
    return math.fsum(loss_b)-math.fsum(loss_a)


class Full(unittest.TestCase):
    def test_witnesses(self):
        rows, refs = manufactured("mixed")
        original = deepcopy((rows, refs))
        s = channel_summary(rows, refs)
        self.assertEqual(original, (rows, refs))
        self.assertLess(len(json.dumps(s, allow_nan=False, indent=2).encode())+1, 100000)
        self.assertGreater(s["domains"]["common6"]["coverage"], s["domains"]["common"]["coverage"])
        for c, (mask, b, a) in zip(s["contrasts"], CONTRASTS, strict=True):
            self.assertEqual((c["mask"], c["comparator"], c["candidate"]), (mask, b, a))
            self.assertAlmostEqual(c["gain_m"], replay(rows, refs, c), delta=1.e-14)
            frame = c["one_bad_frame"]
            for k, method in enumerate((b, a)):
                selection = dict(zip(s["orbits"], frame["records"][k], strict=True))
                actual = replay(rows, refs, c, selection, METHODS.index(method))
                self.assertAlmostEqual(actual, frame["witnessed_m"][k], delta=1.e-14)
            for radius, item in c["channel"].items():
                for k, x in enumerate(item["bias_m"]):
                    self.assertLessEqual(max(map(abs, x)), float(radius))
                    actual = replay(rows, refs, c, bias=x)
                    self.assertAlmostEqual(actual, item["witnessed_m"][k], delta=1.e-14)
                    self.assertLessEqual(abs(item["outer_m"][k]-actual), item["gap_m"][k]+1.e-14)
                    self.assertLessEqual(item["splits"][k], 4096)
                self.assertLessEqual(item["outer_m"][0], c["gain_m"])
                self.assertGreaterEqual(item["outer_m"][1], c["gain_m"])
            small, large = (c["channel"][r] for r in ("0.5", "1"))
            self.assertLessEqual(large["outer_m"][0], small["witnessed_m"][0])
            self.assertGreaterEqual(large["outer_m"][1], small["witnessed_m"][1])

    def test_empty_and_invalid(self):
        rows, refs = manufactured("missing")
        s = channel_summary(rows, refs)
        for d in s["domains"].values():
            self.assertEqual((d["coverage"], d["unevaluated"]), (0., 4202))
        for c in s["contrasts"]:
            self.assertEqual(c["one_bad_frame"]["records"], [[None]*16]*2)
            self.assertEqual(c["gain_m"], 0.)
            for v in c["channel"].values():
                self.assertEqual(v["outer_m"], [0., 0.])
        key = next(iter(refs))
        for bad in (True, 1.0):
            with self.assertRaises(ValueError):
                channel_summary(rows, {**refs, key: bad})
        del refs[key]
        with self.assertRaises(ValueError):
            channel_summary(rows, refs)
        refs[key] = None
        edge = rows[0]["same_edges"][0]
        edge["inv_weight"] += 1
        with self.assertRaises(ValueError):
            channel_summary(rows, refs)
        edge["inv_weight"] -= 1
        rows[0]["spots"][0]["record"] += 1
        with self.assertRaises(ValueError):
            channel_summary(rows, refs)

    def test_refused_service(self):
        rows, refs = manufactured("missing")
        for row in rows:
            row["result"]["status"] = "no_overlap"
            for spot in row["spots"]:
                for mask, n in (("common6", 6), ("common", 10)):
                    spot[mask] = dict(disc_full=False, disc_m=[None]*n)
        s = channel_summary(rows, refs)
        for d in s["domains"].values():
            self.assertEqual((d["evaluated"], d["unavailable_mass"]), (0, 1.))
        for c in s["contrasts"]:
            self.assertEqual(c["one_bad_frame"]["outer_m"], [0., 0.])
        rows[0]["spots"][0]["common"]["disc_m"][0] = 0.
        with self.assertRaises(ValueError):
            channel_summary(rows, refs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
