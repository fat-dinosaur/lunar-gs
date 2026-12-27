"""Artificial arrays only. No cameras or observation files."""
from types import SimpleNamespace
import unittest
import numpy as np

from measure import grid, interpolate, rows
from replay import KS, SHIFTS, summarize


def projection(x, y):
    return SimpleNamespace(sample=x, line=y, valid=np.ones(x.shape, bool), margin=np.full(x.shape, 90.))


class Cases(unittest.TestCase):
    def test_grid(self):
        for k in KS:
            e, n = grid(k)
            self.assertEqual(e.shape, (6, 3969))
            np.testing.assert_array_equal(e[0, :63], np.arange(-63, 63, 2))
            np.testing.assert_array_equal(n[0, ::63], np.arange(-63, 63, 2)+256*k)
            for j, (x, y) in enumerate(SHIFTS.values(), 1):
                np.testing.assert_allclose(e[j]-e[0], x)
                np.testing.assert_allclose(n[j]-n[0], y)

    def test_boundary_and_interpolation(self):
        p = projection(np.array([3.25, 4., 3., 3., 2.9]), np.array([8.5, 8., 8., 8., 8.]))
        p.margin[2] = 64.
        z, reason = interpolate(p, [8, 10, 3, 5], np.array([[-1, 3], [1, 5]]))
        self.assertAlmostEqual(z[0], 3.05185094759972e-5)
        self.assertEqual(list(reason), [0, 2, 1, 4, 2])

    def test_log_common_and_equality(self):
        results = []
        for k in KS:
            e, n = grid(k)
            p = projection(e, n)
            z = np.exp(.1*(e-e[0])+.01*(n-n[0]))
            failure = np.zeros(z.shape, int)
            failure[1, :2] = 2
            failure[2, 1:3] = 4
            data = list(rows(k, p, np.ones(e.shape[1]), z, failure))
            self.assertTrue(all(r["n"] == 3966 for r in data))
            self.assertEqual(data[0]["other_excluded"], 1)
            self.assertAlmostEqual(data[2]["median"], .16)
            self.assertAlmostEqual(data[4]["p90"], .016)
            self.assertEqual(data[2]["shared"], 0)
            results.extend(data)
        self.assertEqual(summarize(results)["verdict"], "unmet")
        for a in results[2:25:5]:
            a["median"] = .025
        self.assertEqual(summarize(results)["hits"], 5)
        self.assertEqual(summarize(results)["verdict"], "met")
        with self.assertRaises(ValueError):
            summarize(results[:-1])


if __name__ == "__main__":
    unittest.main()
