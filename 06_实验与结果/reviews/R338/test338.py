"""Synthetic geometry/association counterchecks. No sealed products needed."""
import unittest

from source338 import np, Bag, visibility
from photo338 import zncc, compare
from roots338 import near, labels
from audit338 import groups, loss


class Tests(unittest.TestCase):
    def test_horizontal_interp(self):
        rng = np.random.default_rng(338)
        r = rng.integers(10, 3000, size=(11, 23)).astype(float)
        # a rightward shift of +2.25 on the left, i.e. x_R = x_L - 2.25
        l = np.zeros_like(r)
        l[:, 3:] = .75*r[:, 1:-2]+.25*r[:, :-3]
        ok = np.ones_like(r, bool)
        s = Bag(left=l, right=r, vl=ok, vr=ok)
        v = Bag(ok=ok, d=np.full_like(r, 2.25))
        z = zncc(s, v, np.array([5, 0]), np.array([13, 13]))
        self.assertAlmostEqual(z[0, 0], 1.)
        self.assertTrue(np.isnan(z[:, 1]).all())
        v.d.fill(-2.25)
        self.assertLess(zncc(s, v, np.array([5]), np.array([13]))[0, 0], .7)

    def test_integer_and_mask(self):
        a = np.arange(7*13, dtype=float).reshape(7, 13)
        ok = np.ones_like(a, bool)
        b = ok.copy()
        b[:, 0] = False
        s = Bag(left=a, right=a, vl=ok, vr=b)
        v = Bag(ok=ok, d=np.ones_like(a))
        def read():
            return zncc(s, v, np.array([3]), np.array([5]))[0, 0]
        self.assertAlmostEqual(read(), 1.)
        v.d.fill(1.01)
        self.assertTrue(np.isnan(read()))
        v.d.fill(1.)
        s.right = np.ones_like(a)
        self.assertTrue(np.isnan(read()))

    def test_threshold(self):
        f = np.array([.7, .69, .8, np.nan, .7])
        w = compare(f, np.array([.5, 0., .69, .3, np.nan]))
        np.testing.assert_equal(w.passed, [True, False, False, False, False])
        self.assertEqual(w.ok.sum(), 3)
        a = np.array([.8])
        self.assertFalse(compare(a, a-.149999).passed[0])

    def test_visibility(self):
        # Points project to -1, .5, 1.5, 1.5, 3, with successively nearer z.
        d = np.array([[1., .5, .5, 1.5, 1., 0.]])
        z = np.array([[1., 2., 2., 1., 1., 1.]])
        ok = d > 0
        np.testing.assert_equal(visibility(Bag(z=z, d=d, ok=ok)), [[1, 3, 2, 4, 4, 0]])
        z[0, 3] = 2.
        np.testing.assert_equal(visibility(Bag(z=z, d=d, ok=ok)), [[1, 4, 4, 4, 4, 0]])

    def test_distance_and_ties(self):
        grid = np.full((5, 14), -1, int)
        grid[0, [1, 5]] = [1, 0]
        f = np.zeros_like(grid, bool)
        f[0, [3, 7, 11]] = True
        f[3, 1] = True
        f[3, 2] = True
        a = near(grid, f, 2)
        np.testing.assert_equal(a.closest, [0, 0, -1, 1, -1])
        np.testing.assert_equal(a.degree, [2, 2])
        np.testing.assert_equal(a.pairs[0], [0, 1])
        np.testing.assert_equal(a.pairs[1], [1, 2])
        t = Bag(state=np.array([2, 1]), num=np.array([2, 0]), splits=np.array([1, 0]),
                cuts=np.array([0, 1]), turn=np.array([15., np.nan]))
        flags = labels(t, a)
        np.testing.assert_equal(flags["rotation"], [4, 4, 0, 1, 0])
        self.assertTrue(flags["any_cut"][0] and not flags["cut"][0])
        rows = {(label, tag):mask for label, tag, mask, _ in groups(flags, a.pairs, False)}
        np.testing.assert_equal(rows["split", "yes"], [True, True])
        np.testing.assert_equal(rows["cut", "unknown"], [False, True])

    def test_missing_not_rewarded(self):
        data = dict(sgbm=np.array([5., 3.]), fixed=np.array([5., 3.]),
                    init=np.array([5., 3.]), adaptive=np.array([np.nan, 1.]))
        first = next(loss("adaptive", "point", data, {"state":np.array([0, 0])}, ([], [])))
        self.assertEqual(first["missing"], 1)
        self.assertEqual(first["raw_bad"], 1)
        self.assertEqual(first["raw_better"], 1)
        self.assertEqual(first["cap_mm"], 500.5)
        self.assertIsNone(first["mae_mm"])


if __name__ == "__main__":
    unittest.main()
