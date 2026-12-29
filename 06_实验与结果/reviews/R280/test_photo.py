"""Small deterministic tests, no camera or scan files."""
from types import SimpleNamespace
import unittest

import numpy as np

from photo import (prepare, sample, summarize, triple, compare_lamps, OK,
                   MISSING, ABSENT, ZERO, LOW, FLAT, HIGH, DARK)


def camera(left, right):
    return SimpleNamespace(left=left, right=right, vl=np.ones_like(left, bool),
                           vr=np.ones_like(right, bool))


def points(cam, ds, x=120):
    return sample(prepare(cam), np.full(len(ds), 5), np.full(len(ds), x), np.array(ds, float))


class Tests(unittest.TestCase):
    def test_slanted(self):
        # A regular, one-to-one row translation d(y)=100+2y. No shadow or occlusion.
        y, x = np.mgrid[-5:6, -120:120]
        def pattern(w):
            return .5+np.where(y % 2 == 0, .5, 1.)*np.sin(w*np.pi/2)/4
        a, b = pattern(x), pattern(x+100+2*y)
        val, code = points(camera(a, b), [100., 102., 92., 108.])
        np.testing.assert_allclose(val, np.array([-19, 19, -19, -19])/29, atol=1e-13)
        self.assertTrue((code == HIGH).all())
        # Applying the per-row true disparities would align all 121 entries.
        off = np.arange(-5, 6)
        np.testing.assert_allclose(a[:, 115:126], b[np.arange(11)[:, None], 20-2*off[:, None]+off])

    def test_wrong_shifts_tie(self):
        a = np.tile(np.arange(160)/160., (11, 1))
        rho, _ = points(camera(a, a), [69, 77, 85])
        np.testing.assert_allclose(rho, 1.)

    def test_support(self):
        a = np.tile(np.arange(128)/128., (11, 1))
        cam = camera(a, a)
        cam.vr[0, 26] = False
        _, state = points(cam, [100, 101, 115, 116, 0, -1, -2, np.nan])
        self.assertEqual((state & 7).tolist(), [MISSING, OK, OK, MISSING, OK, OK, MISSING, ABSENT])
        cam.vl[-1, 125] = False
        self.assertEqual(points(cam, [101])[1][0], MISSING)

    def test_fraction_and_codes(self):
        rng = np.random.default_rng(280)
        a = rng.uniform(.15, .8, (11, 200))
        l = a.copy()
        l[:, 115:126] = .375*a[:, 14:25]+.625*a[:, 15:26]
        rho, status = points(camera(l, a), [100.375])
        self.assertAlmostEqual(rho[0], 1.)
        self.assertEqual(status[0], HIGH)
        for b, tag in [(0*a, ZERO+DARK), (a*.005, LOW+DARK), (0*a+.5, FLAT)]:
            r, codes = points(camera(l, b), [100.])
            self.assertEqual(codes[0], tag)
            self.assertEqual(summarize(r, codes)["valid"], 0)

    def test_empty_and_tails(self):
        r = np.empty(0)
        self.assertEqual(summarize(r, r.astype(np.uint8))["median"], None)
        self.assertEqual(triple(np.empty((3, 0)), ("Q", "minus8", "plus8"), True)["verdict"], "small")
        a = np.array([[[.95, .8], [.5, .95], [.3, .4]], [[.98, .5], [.6, .95], [.3, .4]]])
        v = compare_lamps(a, np.ones(2, bool))
        self.assertEqual((v["Q_over_S"], v["S_over_Q"]), (1, 0))
        self.assertEqual(summarize(np.array([.2999, .3]), np.zeros(2, np.uint8))["lt03"], 1)


if __name__ == "__main__":
    unittest.main()
