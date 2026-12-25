"""Independent numerical/finite checks on the built-in layout, all heights synthetic."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
from collections import defaultdict
from fractions import Fraction as F
import json
import unittest
import numpy as np

import double_difference as d


def sign(x):
    return (x > 0) - (x < 0)


def local_witness(squares, cols, s, r):
    """Construct channel paths, holding increments at zero between used rectangles."""
    a, b, y = cols
    steps = {}
    for corners, _ in squares:
        row = int(corners[2].split("/")[1])
        steps[row] = r * s * sign(d._T(b, corners) - d._T(a, corners))
    values = {}
    for k in y:
        _, row, spot = k.split("/")
        v = sum(delta for j, delta in steps.items() if j <= int(row))
        values[k] = v if spot == "4" else -v if spot == "3" else 0
    return values


def projection_witness(w, coef, s, r):
    # Backward cumulative sums, independent of the forward summation in _rate.
    out = {}
    for spot in "12345":
        group = sorted((k for k in coef if k[-1] == spot), key=lambda k: int(k.split("/")[1]))
        if not group:
            continue
        out[group[0]] = 0
        for j in range(1, len(group)):
            a, b = group[j - 1 : j + 1]
            n = int(b.split("/")[1]) - int(a.split("/")[1])
            tail = sum(w[k] * coef[k] for k in group[j:])
            out[b] = out[a] + n * r * s * sign(tail)
    return out


def check_change(z, r):
    for spot in "12345":
        vals = sorted((int(k.split("/")[1]), v) for k, v in z.items() if k[-1] == spot)
        assert all(abs(u - v) <= r * (j - i) for (i, u), (j, v) in zip(vals, vals[1:]))


class TestDD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = d.keys()
        cls.zero = dict.fromkeys(cls.ids, 0)
        cls.zz = {k: F((i * 17) % 41 - 20, 11) for i, k in enumerate(cls.ids)}
        cls.qq = {k: F((i * 19) % 29 - 14, 5) for i, k in enumerate(cls.ids)}
        cls.rr = {k: F((i * 7) % 11 - 5, 8) for i, k in enumerate(cls.ids)}
        cls.pred = dict(
            gs=cls.zz, inverse=cls.qq, one=cls.zero, two=cls.zz, three=cls.qq, four=cls.rr
        )

    def test_layout(self):
        self.assertEqual(len(set(self.ids)), 1266)
        for orb, (frames, squares, w) in d._DESIGNS.items():
            self.assertEqual(sum(w.values()), 1)
            self.assertEqual(sum(v for _, v in squares), 1)
            for ks, _ in squares:
                a, b, c, e = ks
                self.assertEqual(
                    d._T(self.zz, ks), (self.zz[e] - self.zz[b]) - (self.zz[c] - self.zz[a])
                )
                self.assertEqual(int(c.split("/")[1]) - int(a.split("/")[1]), 1)
            # Independent rank via 3->4 chain decomposition on each station.
            self.assertEqual(len(squares), len(frames) - len(d._layout(orb)))

    def test_dense_oracle(self):
        for orb, (fs, squares, w) in d._DESIGNS.items():
            for step in (0, 4, 7):
                keys = [k for i, k in enumerate(w) if not step or i % step]
                n = len(keys)
                idx = {k: i for i, f in enumerate(fs) for k in f}
                X = np.zeros((n, len(fs) + 5))
                for j, k in enumerate(keys):
                    X[j, idx[k]] = 1
                    X[j, len(fs) + int(k[-1]) - 1] = 1
                root = np.sqrt([float(w[k]) for k in keys])[:, None]
                Y = np.array([[float(v[k]) for v in (self.zz, self.qq, self.rr)] for k in keys])
                fit, _, rank, _ = np.linalg.lstsq(X * root, Y * root, rcond=1e-11)
                exact, Z = d._project(fs, w, set(keys), [self.zz, self.qq, self.rr])
                self.assertEqual(n - rank, exact)
                vals = np.array([[float(v[k]) for v in Z] for k in keys])
                np.testing.assert_allclose(vals, Y - X @ fit, rtol=1e-9, atol=1e-9)
                for v in Z:
                    for f in fs:
                        self.assertEqual(sum(v[k] for k in f if k in v), 0)
                    for spot in "12345":
                        self.assertEqual(sum(w[k] * v[k] for k in keys if k[-1] == spot), 0)
                self.assertEqual(d._project(fs, w, set(keys), Z)[1], Z)

    def test_decomposition(self):
        for orb, (fs, squares, w) in d._DESIGNS.items():
            rank, (p,) = d._project(fs, w, set(w), [self.zz])
            groups = defaultdict(list)
            for f in fs:
                a, b = f[:2]
                groups["34"].append((self.zz[b] - self.zz[a], w[a] / 2))
                if len(f) == 3:
                    k = f[2]
                    groups[k[-1]].append(
                        (self.zz[k] - (self.zz[a] + self.zz[b]) / 2, 2 * w[k] / 3)
                    )
            energy = 0
            for group in groups.values():
                mean = sum(z * t for z, t in group) / sum(t for _, t in group)
                energy += sum(t * (z - mean) ** 2 for z, t in group)
            self.assertEqual(energy, sum(w[k] * p[k] ** 2 for k in p))
            self.assertEqual(rank, sum(len(row) - 1 for row in groups.values()))

    def test_six_cycle_and_tree(self):
        # No two synthetic frames below share a full spot pair. One six-cycle survives.
        fs = [("1/1/1", "1/1/2"), ("1/2/2", "1/2/3"), ("1/3/3", "1/3/1")]
        w = {k: F(1, 6) for f in fs for k in f}
        z = {k: int(k == "1/1/1") for k in w}
        rank, (v,) = d._project(fs, w, set(w), [z])
        self.assertEqual(rank, 1)
        self.assertEqual({abs(x) for x in v.values()}, {F(1, 6)})
        rank, (v,) = d._project(fs, w, set(w) - {"1/3/3"}, [z])
        self.assertEqual(rank, 0)
        self.assertFalse(any(v.values()))

    def test_invariance_and_order(self):
        def shifted(col, t):
            out = {}
            for k, z in reversed(list(col.items())):
                o, r, s = map(int, k.split("/"))
                out[k] = z + t * (F(r * r, 29) + F(o * s, 17))
            return out

        result = d.score(self.pred, self.rr)
        other = {
            name: shifted(col, i + 1)
            for i, (name, col) in enumerate(reversed(list(self.pred.items())))
        }
        by_key = {k: {m: v[k] for m, v in other.items()} for k in reversed(self.ids)}
        replay = d.score(by_key, shifted(self.rr, -1))
        self.assertEqual(json.dumps(result, allow_nan=False), json.dumps(replay, allow_nan=False))
        rev = d.score(dict(self.pred, gs=self.qq, inverse=self.zz), self.rr)
        for kind in ("closure", "projection"):
            a, b = (
                r["comparisons"]["inverse"][kind]["equal_orbit"]["full"] for r in (result, rev)
            )
            self.assertEqual(a["gap"], -b["gap"])
            self.assertEqual(a["tie_m_per_record"], b["tie_m_per_record"])
            self.assertEqual(
                result["comparisons"]["two"][kind]["equal_orbit"]["full"]["visible"], False
            )

    def test_rate_witness(self):
        for orb, (frames, sq, w) in d._DESIGNS.items():
            cols = tuple({k: v[k] for k in w} for v in (self.zz, self.qq, self.rr))
            for op in (d._closure, d._projection):
                part = op(frames, sq, w, set(w), cols)
                rows = part["rows"]
                f = abs if op == d._closure else lambda x: x * x
                gap = sum(t * (f(b) - f(a)) for a, b, y, t in rows)
                if not gap:
                    continue
                if op == d._closure:
                    r = d._first_tie(rows, gap)
                    z = local_witness(sq, cols, sign(gap), r)
                else:
                    r = abs(gap) / part["rate"]
                    _, (a, b) = d._project(frames, w, set(w), cols[:2])
                    z = projection_witness(w, {k: b[k] - a[k] for k in w}, sign(gap), r)
                check_change(z, r)

                def changed(factor):
                    y = {k: cols[2][k] + factor * z[k] for k in w}
                    data = op(frames, sq, w, set(w), (*cols[:2], y))
                    return sum(t * (f(b) - f(a)) for a, b, y, t in data["rows"])

                self.assertEqual(changed(1), 0)
                self.assertGreater(sign(gap) * changed(F(99, 100)), 0)
                self.assertEqual(float(r), d._summarize([part])["full"]["tie_m_per_record"])

    def test_eight_orbit_threshold(self):
        for op in (d._closure, d._projection):
            cases = []
            for orb, (fs, sq, w) in d._DESIGNS.items():
                a, b, y = ({k: v[k] for k in w} for v in (self.zz, self.qq, self.rr))
                if orb in ("1028", "2593", "8155"):
                    a, b = b, a
                cols = a, b, y
                cases.append((fs, sq, w, cols, op(fs, sq, w, set(w), cols)))
            f = abs if op == d._closure else lambda x: x * x
            rows = [(a, b, y, t / 8) for *_, p in cases for a, b, y, t in p["rows"]]
            gap = sum(t * (f(b) - f(a)) for a, b, y, t in rows)
            self.assertNotEqual(gap, 0)
            r = (
                d._first_tie(rows, gap)
                if op == d._closure
                else abs(gap) * 8 / sum(p["rate"] for *_, p in cases)
            )
            self.assertEqual(
                d._summarize([p for *_, p in cases])["full"]["tie_m_per_record"], float(r)
            )
            total = 0
            for fs, sq, w, cols, part in cases:
                if op == d._closure:
                    z = local_witness(sq, cols, sign(gap), r)
                else:
                    _, (a, b) = d._project(fs, w, set(w), cols[:2])
                    z = projection_witness(w, {k: b[k] - a[k] for k in w}, sign(gap), r)
                check_change(z, r)
                new = op(fs, sq, w, set(w), (*cols[:2], {k: cols[2][k] + z[k] for k in w}))
                total += sum(t * (f(b) - f(a)) for a, b, y, t in new["rows"])
            self.assertEqual(total, 0)

    def test_missingness(self):
        # Drop spot 3 of one middle frame. Both incident rectangles are lost.
        f = d._layout("1723")[0][1][0]
        miss = dict(self.qq)
        miss[f] = None
        out = d.score(dict(self.pred, inverse=miss), self.rr)
        comp = out["comparisons"]["inverse"]
        self.assertFalse(comp["all_keys_complete"])
        self.assertEqual(comp["closure"]["equal_orbit"]["n"], 391)
        self.assertIsNone(comp["projection"]["equal_orbit"]["full"])
        self.assertEqual(comp["closure"]["equal_orbit"]["status"], "partial")
        self.assertTrue(out["comparisons"]["one"]["all_keys_complete"])
        empty = d.score(self.pred, dict.fromkeys(self.ids, None))
        for mode in ("closure", "projection"):
            row = empty["comparisons"]["inverse"][mode]["equal_orbit"]
            self.assertEqual(row["status"], "missing")
            self.assertIsNone(row["conditional"])
        json.dumps(empty, allow_nan=False)

    def test_invalid(self):
        for value in [float("nan"), float("inf"), "1", True]:
            with self.assertRaises(ValueError):
                d.score(self.pred, {**self.zero, self.ids[0]: value})
        with self.assertRaises(ValueError):
            d.score(self.pred, dict(list(self.zero.items())[1:]))
        with self.assertRaises(ValueError):
            d.score({"gs": self.zero, "inverse": self.zero}, self.zero)
        with self.assertRaises(ValueError):
            d.score(dict(self.pred, inverse=dict(self.zero, extra=0)), self.zero)


if __name__ == "__main__":
    unittest.main(verbosity=2)
