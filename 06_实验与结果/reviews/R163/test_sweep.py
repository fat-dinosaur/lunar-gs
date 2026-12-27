"""Small exact checks with artificial coordinates only."""
import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep as s


def points(*pairs):
    return s.point_support(*zip(*pairs))


class Geometry(unittest.TestCase):
    def test_integer_edges(self):
        found = points((1, 2), (1, 2.5), (1.25, 2), (1.5, 2.5), (np.nextafter(1., 0.), 2))
        self.assertEqual([len(x) for x in found], [1, 2, 2, 4, 2])
        self.assertEqual(found[0], {(2, 1)})
        self.assertEqual(found[-1], {(2, 0), (2, 1)})

    def test_occupancy_and_growing_map(self):
        occ = s.Occupancy()
        truth = {7: set(), 6: set()}
        for dx, dy in [(300, 500), (0, 0), (2173, 3732)]:
            u = dx + np.arange(170).reshape(2, 85)/4
            v = dy + np.arange(170).reshape(2, 85)/3
            occ.add(u, v)
            for n, sl in s.SPAN.items():
                for x, y in zip(u[:, sl].flat, v[:, sl].flat, strict=True):
                    truth[n].update((i, j) for i in range(int(y)-1, int(y)+3)
                                    for j in range(int(x)-1, int(x)+3)
                                    if (1-abs(i-y)) > 0 and (1-abs(j-x)) > 0)
                self.assertTrue(all(occ.seen(n, z) for z in truth[n]))
                self.assertEqual(occ.bits[n-6].sum(), len(truth[n]))

    def test_points_vs_native(self):
        def pair(b, a):
            used = points(a)[0]
            r = s.tally(points(*b), used, used.__contains__)
            return (r["same"], r["native"], r["same_points"], r["points"])
        self.assertEqual(pair([(1.25, 1.25)], (.25, .25)), (1, 4, 1, 1))
        self.assertEqual(pair([(1.25, 1.25), (1.75, 1.75), (4.25, 4.25)], (4.5, 4.5)),
                         (4, 8, 1, 3))

    def test_cross_label(self):
        a = points((.25, .25), (2.25, .25))
        b = points((2.25, .25), (4.25, .25))
        f = s.tally([b[0]], a[0], (a[0] | a[1]).__contains__)
        r = s.tally([a[0]], b[0], (b[0] | b[1]).__contains__)
        self.assertEqual((f["same"], f["scan"], r["same"], r["scan"]), (0, 4, 0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
