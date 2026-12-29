"""Synthetic counterexamples; no local products needed."""
import unittest
import numpy as np

from light30 import decomposition, strong
from locked import addresses, edges
from split import correlation, moments, values
from verify import verdict


def metrics(e):
    a, b = e.T
    return abs(e).mean(), abs(b-a).mean()


class Examples(unittest.TestCase):
    def test_support_reversal(self):
        # E0 is eligible under both lights. Each light also admits one different identical-cost edge.
        raw = np.array([[1., -1.], [6., 6.]])
        pc = np.array([[2., 2.], [2., -2.]])
        self.assertEqual(metrics(raw), (3.5, 1.))
        self.assertEqual(metrics(pc), (2., 2.))
        self.assertEqual(metrics(raw[:1]), (1., 2.))
        self.assertEqual(metrics(pc[:1]), (2., 0.))

    def test_reference(self):
        a = np.array([1., 1., -1., -1.])
        b = np.array([1., -1., 1., -1.])
        q = 3*np.array([1., -1., -1., 1.])
        self.assertEqual(correlation(a, b), 0.)
        self.assertAlmostEqual(correlation(a-q, b-q), .9)
        r = np.array([[3., 3.]])
        p = np.array([[1., -1.]])
        self.assertEqual(metrics(r), (3., 0.))
        self.assertEqual(metrics(p), (1., 2.))
        self.assertGreater(metrics(r-p)[1], metrics(p-p)[1])

    def test_covariance_is_not_l1(self):
        e = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]]+[[0, 0]]*4, float)
        f = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]*2, float)
        np.testing.assert_array_equal(np.sort(e, axis=0), np.sort(f, axis=0))
        for arr in (e, f):
            row = {}
            moments(row, *arr.T, *values(*arr.T))
            self.assertEqual(row["mse"], 1.)
            self.assertEqual(row["corr"], 0.)
        self.assertEqual((metrics(e)[1], metrics(f)[1]), (.5, 1.))

    def test_clipping(self):
        gap, loss, hit, both, extra = values(np.array([1001., 1001.]), np.array([1002., -1002.]))
        np.testing.assert_equal(loss, [1., 2003.])
        np.testing.assert_equal(extra, [1., 3.])
        self.assertTrue((hit & both).all())
        self.assertNotEqual(loss[-1]-extra[-1], min(abs(gap[-1]), 1000.))

    def test_blind_modes(self):
        y, x = np.indices((64, 64))
        ramp = (x+y-63)/63.
        chess = (-1.)**(x+y)
        for h in (4, 16):
            for a in (ramp, ramp.T):
                np.testing.assert_allclose(a[h:]-a[:-h], h/63.)
            for a in (chess, chess.T):
                np.testing.assert_allclose(a[h:]-a[:-h], 0.)
        self.assertLess(abs(ramp).mean(), 3.)

    def test_no_wrap(self):
        mask = np.ones((2, 17, 20), bool)
        links, same = edges(addresses(mask.shape), mask)
        self.assertEqual(len(links["x4"][0]), 2*17*16)
        self.assertTrue(all(len(a) == 8 for a, _ in same.values()))
        for a, b in links.values():
            np.testing.assert_array_equal(a//340, b//340)

    def test_mixed_updates(self):
        # Isolated endpoints and the sign of the edge error matter.
        rng = np.random.default_rng(306)
        e = rng.normal(size=200)
        keep = rng.random(196) < .6
        i = np.arange(196)[keep]
        j = i+4
        d = np.bincount(np.r_[i, j], minlength=len(e))
        row = {}
        moments(row, e[i], e[j], *values(e[i], e[j]))
        self.assertAlmostEqual(row["A"]-abs(e).mean(), np.mean((d-d.mean())*abs(e))/d.mean())

    def test_interlamp(self):
        a = np.array([1., -1.])
        z = decomposition(a, a)
        self.assertEqual((z["T"], z["D"], z["K"]), (1., 0., 1.))
        z = decomposition(a, -a)
        self.assertEqual((z["T"], z["D"], z["K"]), (1., 2., -1.))
        self.assertEqual(verdict(1., 2., -1.), (2., "pass"))
        self.assertEqual(verdict(1., .8, .2), (.8, "fail"))
        for dt in (0., -1., 1.e-10):
            self.assertEqual(verdict(dt, 1., dt-1.), (None, "no_increase"))

    def test_gate(self):
        r = np.broadcast_to(np.arange(15, dtype=np.uint16)*120+200, (9, 15))
        valid = np.ones_like(r, bool)
        right = valid.copy()
        right[:, -1] = False
        flag = strong(r, r, valid, right, np.array([10, 10]), np.array([4, 4]), np.array([1., .5]))
        self.assertEqual(flag.tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
