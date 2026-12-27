"""Independent integer/rational and scalar checks of the R203 diagnostic."""
from __future__ import annotations

import csv
import math
import unittest
from collections import defaultdict
from fractions import Fraction
from itertools import product
from statistics import median

import numpy as np

import profiles as p
import timing


def rational_grid(g, model):
    if model == "north":
        design = [Fraction(i, 14) for i in range(15)]
    else:
        field = "v1" if model == "A1" else "v2"
        v = [Fraction(str(c[field])) for c in g["centers_0m"]]
        design = [(x-v[0])/(v[-1]-v[0]) for x in v]
        if model == "shuffle":
            design = [design[(7*i) % 15] for i in range(15)]
    return {(a, b): tuple(round((1-x)*a + x*b) for x in design)
            for a, b in product(range(-48, 49), repeat=2)}


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.panels, cls.support, cls.rec, _ = p.inputs()
        cls.primary = rational_grid(cls.g, "A2")

    def test_rational_grids(self):
        for key in ("north", "A1", "A2", "shuffle"):
            exact = self.primary.copy() if key == "A2" else rational_grid(self.g, key)
            ends, t = p.candidates(self.g, key)
            self.assertEqual(len(exact), len(ends))
            for pair, row in zip(ends.tolist(), (t-48).tolist(), strict=True):
                self.assertEqual(exact.pop(tuple(pair)), tuple(row))
            self.assertFalse(exact)

    def test_scalar_folds(self):
        # Exhaust all 240 main fits independently of NumPy median or fit().
        with (p.HERE / "folds.csv").open(encoding="utf-8", newline="") as f:
            published = {(int(r["width_m"]), r["method"], int(r["k"])): r
                         for r in csv.DictReader(f) if r["model"] == "A2"}
        self.assertEqual(len(published), 240)
        for width, method in product((64, 128), p.D4):
            raw = [{q["t"]: q["peak"][p.D4.index(method)]
                    for q in self.panels[width, k]["rows"]} for k in range(-7, 8)]
            joint = [{t: arr[0][2] if arr[0] else -1 for t, arr in r.items()} for r in raw]
            for i in range(15):
                r = published[width, method, i-7]
                train = list(range(max(0, i-1))) + list(range(i+2, 15))
                best, ties, options = -math.inf, [], defaultdict(lambda: -math.inf)
                for ends, t in self.primary.items():
                    val = median([joint[j][t[j]] for j in train])
                    options[t[i]] = max(options[t[i]], val)
                    if val > best:
                        ties.clear()
                        best = val
                    if val == best:
                        ties.append(ends)
                a, b = min(ties, key=lambda ab: (abs(ab[1]-ab[0]), max(map(abs, ab)),
                                                 abs(ab[0])+abs(ab[1]), ab))
                hat = self.primary[a, b][i]
                self.assertEqual((a, b, hat, len(ties)), tuple(int(r[x]) for x in
                                                               ("a", "b", "tau", "ties")))
                self.assertEqual({int(z) for z in r["options"].split("|")},
                                 {t for t, val in options.items() if val == best})
                self.assertAlmostEqual(best, float(r["obj"]), delta=1.e-11)
                self.assertEqual(sum(v >= best-.001 for v in options.values()), int(r["near"]))
                margin = best-max(v for t, v in options.items() if t != hat)
                self.assertAlmostEqual(margin, float(r["margin"]), delta=1.e-11)

                def score(t):
                    _, x, y = raw[i][t]
                    if not x or not y or x[3] is None or y[3] is None:
                        return -1
                    return min(x[3], y[3])

                self.assertAlmostEqual(score(hat), float(r["score"]), delta=1.e-11)
                # In these data all winners of the corresponding constant fit are unique.
                self.assertEqual(int(r["const_ties"]), 1)
                bounds = [score(t)-score(int(r["const_tau"])) for t in options if options[t] == best]
                self.assertAlmostEqual(min(bounds), float(r["gain_min"]), delta=1.e-11)
                self.assertAlmostEqual(max(bounds), float(r["gain_max"]), delta=1.e-11)

    def test_flat_tie_and_exclusion(self):
        grid = p.candidates(self.g, "A2")
        j = np.zeros((15, 97))
        out = p.fit(j, grid)
        self.assertTrue(all(x["a"] == x["b"] == 0 and x["ties"] == 9409
                            and len(x["options"]) == 97 for x in out))
        j[6:9, :] = np.eye(3, 97)
        self.assertEqual(p.fit(j, grid)[7], out[7])
        j = np.tile(np.linspace(-1, 1, 97), (15, 1))
        ref = p.fit(j, grid)[7]
        self.assertEqual(ref["tau"], 48)
        j[6:9, :] = j[6:9, ::-1]
        self.assertEqual(p.fit(j, grid)[7], ref)

    def test_failures_and_threshold(self):
        z = p.point(0, [[], [], []], {}, 0)
        self.assertFalse(z.valid)
        self.assertEqual(z.score, -1.)
        self.assertIsNone(z.disjoint)
        a, b, c = [0, 1, .96], [2, 1, .96, .96], [6, 1, .96, .96]
        self.assertTrue(p.point(0, [a, b, c], {}, 0).witness)
        c[0] = 6.5
        self.assertFalse(p.point(0, [a, b, c], {}, 0).witness)
        c[3] = None
        self.assertEqual(p.point(0, [a, b, c], {}, 0).score, -1.)

    def test_fold_counterexample(self):
        result = timing.fold_example()
        ref = [int(self.rec[64, "I", k]["hold_tau"]) for k in range(-7, 8)]
        self.assertEqual(result["selected"], ref)
        self.assertEqual(sum(result["shared_histogram"].values()), 105)

    def test_nonuniform_fourier(self):
        t = np.array([c["v2"] for c in self.g["centers_0m"]])
        t = (t-t[0])*self.g["timing"][1]["period_us"]*1.e-6
        ex = timing.interpolate(t)
        frequencies = np.arange(38, 53)*ex["step_Hz"]
        f = np.exp(2j*np.pi*np.outer(t, frequencies))/np.sqrt(15.)
        self.assertGreaterEqual(np.linalg.svd(f, compute_uv=False)[-1], 1-ex["eta"])
        # Test the complete 15-coordinate basis, not just the example ramp.
        self.assertLess(np.max(np.abs((f @ np.linalg.inv(f)).real-np.eye(15))), 1.e-11)

    def test_row_gaps(self):
        bands = timing.overlap(self.panels)
        for m, track in enumerate(("A1", "A2")):
            self.assertEqual(bands["combined"][track]["pairs"], 420)
            self.assertEqual(bands["combined"][track]["smallest"][0], (189, 19)[m])
            self.assertEqual(bands["combined"][track]["overlaps"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
