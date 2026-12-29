"""Independent checks on public vertices, image-domain logic and synthetic bounds."""
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np
import terrain278 as t

HERE = Path(__file__).resolve().parent


def winding_grid(layers):
    """Classify pixel centers by signed winding, without intersections or sorting."""
    grid = np.zeros((1216, 1936), dtype=np.uint8)
    xx = 2*np.arange(grid.shape[1], dtype=np.int64)[None, :]+1
    for name, vertices in layers:
        winding = np.zeros(grid.shape, dtype=np.int16)
        for (x, y), (u, v) in zip(vertices, vertices[1:]+vertices[:1]):
            # Positive x ray, strict crossing to its right. Center y is never a vertex y.
            for i in range(min(y, v), max(y, v), 64):
                j = min(i+64, max(y, v))
                yy = 2*np.arange(i, j, dtype=np.int64)[:, None]+1
                det = (u-x)*(yy-2*y) - (v-y)*(xx-2*x)
                if v > y:
                    winding[i:j] += det > 0
                else:
                    winding[i:j] -= det < 0
        grid[winding != 0] = "UTPX".index(name)
    return grid


class CheckRegions(unittest.TestCase):
    def test_all_centers(self):
        independent = [json.loads((HERE / f"reader{j}.json").read_text("utf-8"))
                       for j in (1, 2)]
        for s in "ABC":
            for i, arr in enumerate(t.labels(s)):
                self.assertEqual(arr.dtype, np.uint8)
                ref = winding_grid(independent[i][s])
                self.assertEqual(int(np.count_nonzero(ref != arr)), 0, (s, i+1))

    def test_tie_and_overwrite(self):
        left = [[0, 0], [2, 0], [0, 2]]
        right = [[2, 2], [0, 2], [2, 0]]
        for sign in (1, -1):
            a = ["T", left[::sign]]
            b = ["X", right[::sign]]
            np.testing.assert_array_equal(t.raster([a], (2, 2)), [[1, 0], [0, 0]])
            for layers in ([a, b], [b, a]):
                np.testing.assert_array_equal(t.raster(layers, (2, 2)), [[1, 3], [3, 3]])
        fill = ["T", [[0, 0], [0, 3], [3, 3], [3, 0]]]
        gap = ["U", [[1, 1], [2, 1], [2, 2], [1, 2]]]
        np.testing.assert_array_equal(t.raster([fill, gap], (3, 3)),
                                      [[1, 1, 1], [1, 0, 1], [1, 1, 1]])

    def test_reject_invalid(self):
        for vertices in (
            [[0, 0], [0, 2], [2, 2], [0, 0]],  # repeat
            [[0, 0], [2, 2], [0, 2], [2, 0]],  # self-cross
            [[0, 0], [3, 0], [1, 0], [1, 1]],  # backtrack
            [[0, 0], [3, 0], [3, 3], [1, 0], [0, 3]],  # self-touch
            [[0, 0], [1.0, 0], [1, 1]],
            [[0, 0], [4, 0], [0, 1]],
            [[-1, 0], [1, 0], [0, 1]],
        ):
            with self.assertRaises(ValueError):
                t.raster([["T", vertices]], (3, 3))
        self.assertRaises(ValueError, t.labels, "D")
        a = np.zeros((2, 3), np.uint8)
        self.assertRaises(ValueError, t.combine, a, a.T)
        self.assertRaises(ValueError, t.combine, a, a+4)
        self.assertRaises(ValueError, t.combine, a, a, a)
        self.assertRaises(ValueError, t.combine, a, a, a.T > 0)
        self.assertRaises(ValueError, t.combine, a, np.ma.array(a))
        self.assertRaises(ValueError, t.bounds, a == 0, a > 0, a == 0, a > 0)

    def test_all_code_pairs(self):
        a, b = np.indices((4, 4), dtype=np.uint8)
        for ok in (True, False):
            r = t.combine(a, b, np.full((4, 4), ok))
            for i, j in product(range(4), repeat=2):
                pair = "UTPX"[i]+"UTPX"[j]
                upper = "T" in pair or "P" in pair
                expected = dict(domain=True, lower=pair == "TT", upper=upper,
                                band=upper and pair != "TT", other=pair == "XX",
                                unresolved=pair in ("UX", "XU", "UU"),
                                not_excluded=pair != "XX", disagree=i != j,
                                opposed=pair in ("TX", "XT"))
                self.assertEqual({k: bool(v[i, j]) for k, v in r.items()},
                                 {k: ok and v for k, v in expected.items()})

    def test_lookup(self):
        mask = np.zeros((1216, 1936), bool)
        mask[12, 3] = mask[1215, 1935] = True
        r = {"example": mask}
        z = t.sample(r, [3, 12, 1935], [12, 3, 1215])
        self.assertEqual(z["example"].tolist(), [True, False, True])
        for x, y in ((-1, 0), (1936, 1), (1, 1216), (0, -1), (0., 1), ([2, 3], [2])):
            self.assertRaises(ValueError, t.sample, r, x, y)

    def test_sharp_for_every_four_unit_problem(self):
        # Independent enumeration. Append a mandatory success and optional failure
        # outside the eligible set, to test that neither changes any bound.
        eligible = np.array([True]*4+[False, False])
        for membership in product(range(3), repeat=4):
            certain = {i for i, c in enumerate(membership) if c == 2}
            maybe = [i for i, c in enumerate(membership) if c == 1]
            feasible = [certain | {x for x, b in zip(maybe, bits) if b}
                        for bits in product(range(2), repeat=len(maybe))]
            c = np.array((*membership, 2, 1))
            for binary in product(range(2), repeat=4):
                wins = {i for i, b in enumerate(binary) if b}
                ans = t.bounds(c == 2, c > 0, eligible, np.array((*binary, 1, 0), bool))
                def extrema(it):
                    values = list(it)
                    return (min(values), max(values)) if values else (None, None)
                expected = dict(
                    eligible_n=4, eligible_success_n=len(wins),
                    terrain_n=extrema(len(g) for g in feasible),
                    terrain_success_n=extrema(len(g & wins) for g in feasible),
                    success_share_on_terrain=extrema(len(g & wins)/len(wins)
                                                     for g in feasible if wins),
                    rate_given_nonempty_terrain=extrema(len(g & wins)/len(g)
                                                        for g in feasible if g))
                self.assertEqual(ans, expected, (membership, binary))


if __name__ == "__main__":
    unittest.main(verbosity=2)
