"""Small deterministic checks with no POLAR pixels or references."""
import unittest

import numpy as np

from predict import peaks, surface, support
from score import shape, stratum, transition


class Synthetic(unittest.TestCase):
    def test_plane_and_fallback(self):
        v, u = np.indices((25, 180))
        d = np.where((u > 95) & (v > 0), 80 + .05*(u-125) + .1*v, np.nan).astype('float32')
        d[11, 125] = 64
        seeds = np.where(support(d), d, np.nan)
        seeds[9:14, 125:128] = np.nan
        valid = np.ones_like(d, bool)
        pred, radius, _, _ = surface(d, seeds, valid, (4, 12))
        # Independent ridge normal equation for one asymmetric window.
        sel = (abs(u-125) <= 4) & (abs(v-11) <= 4) & np.isfinite(seeds)
        a = np.column_stack((np.ones(sel.sum()), u[sel]-125, v[sel]-11))
        beta = np.linalg.solve(a.T@a + np.diag([0, .16, .16])*sel.sum(), a.T@seeds[sel])
        self.assertAlmostEqual(pred[11, 125], beta[0], places=5)
        self.assertEqual(radius[11, 125], 4)
        self.assertTrue(np.array_equal(np.isfinite(pred), np.isfinite(d)))
        valid[11, 125-round(beta[0])] = False
        self.assertEqual(surface(d, seeds, valid, (4,))[0][11, 125], 64)
        seeds[:] = np.nan
        self.assertTrue(np.array_equal(surface(d, seeds, valid, (4,))[0], d, equal_nan=True))

    def test_peak_sign_and_texture(self):
        left = np.random.default_rng(42).integers(0, 256, size=(35, 240), dtype=np.uint8)
        right = np.roll(left, -80, axis=1)
        d = np.full(left.shape, 79.75, 'float32')
        select = np.zeros(left.shape, bool)
        select[5:-5, 120:220] = True
        valid = np.ones_like(select)
        for image, other, textured in ((left, right, True), (left*0, right*0, False)):
            est = peaks(image, other, valid, valid, d, select, ~select)
            if textured:
                self.assertGreater(np.isfinite(est).sum(), .98 * select.sum())
                self.assertTrue(79.75 < np.nanmedian(est) < 80.1)
            else:
                self.assertFalse(np.isfinite(est).any())

    def test_scoring(self):
        old = np.array([20., 25., 1000., 1001.])
        new = np.array([20., 1001., 100., 90.])
        self.assertEqual(stratum(old, [1., 3., 4., 1.]).tolist(), [0, 1, 2, 3])
        s = transition(old, new, slice(None))
        self.assertEqual((s['new_gross'], s['rescued100'], s['retained20']), (1, 1, 1))
        v, u = np.indices((17, 18))
        ok = np.ones_like(u, bool)
        ok[0, 0] = False
        geom = shape(u+v, v-u, ok)
        self.assertEqual((geom['strong'], geom['strong_sign']), (50, 17))


if __name__ == '__main__':
    unittest.main()
