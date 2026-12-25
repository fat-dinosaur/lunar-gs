"""Adversarial tests against false confidence. No terrain or altimeter data."""
from dataclasses import asdict
import unittest
import numpy as np

from guarded import challengers, veto, peaks, orientation, distinct_neighbors
from dense import winner, robust_initial
from sweep import peaks as suppressed
from sweep import Peak


class Vetoes(unittest.TestCase):
    def test_second_lobe_suppressed(self):
        hh = np.arange(-192, 193, 16)
        bb = np.arange(-9, 10, 3)
        c = np.full((len(hh), len(bb)), -np.inf)
        c[hh == 0, 3] = .93
        c[hh == 64, 3] = .92
        c[hh == -144, 3] = .74
        found = suppressed(c, hh, bb)
        self.assertEqual([p.height_m for p in found], [0., -144.])
        top = asdict(found[0])
        rivals = challengers(c, hh, bb, top)
        self.assertEqual([p.height_m for p in rivals], [64., -144.])
        self.assertEqual(veto(top, rivals)[0], "local_competitor")
        self.assertEqual(veto(top, found[1:])[0], "ok")
        self.assertEqual(veto(top, [None, Peak(20., 3., .92)])[0], "unresolved_competition")
        self.assertEqual(veto(top, [Peak(0., 3.01, .92)])[0], "local_competitor")

    def test_replicated_corner(self):
        a = np.full((12, 12), np.nan)
        a[:2, :2] = 3.
        old = robust_initial(a, np.zeros_like(a), np.ones_like(a), np.ones_like(a))
        self.assertTrue(np.isfinite(old[0, 0]))
        self.assertFalse(np.isfinite(distinct_neighbors(a, np.isfinite(a))).any())
        a[:] = -10.
        new = distinct_neighbors(a, np.isfinite(a))
        self.assertTrue(np.isnan(new[0, 2]))
        self.assertEqual(new[1, 1], -10.)
        self.assertTrue((new[2:-2, 2:-2] == -10.).all())

    def test_local_rival(self):
        levels = np.arange(-24, 25, 2)
        for spacing in (-10, -4, -2, 2, 4, 10):
            with self.subTest(spacing=spacing):
                cost = np.zeros((len(levels), 1, 1))
                cost[levels == 0] = .92
                cost[levels == spacing] = .92 if abs(spacing) == 2 else .91
                self.assertGreater(winner(cost, levels)[2].item(), .8)
                self.assertLess(peaks(cost, levels)[2].item(), .025)
        cost = np.exp(-levels[:, None, None]**2/400)
        self.assertEqual(peaks(cost, levels)[2].item(), winner(cost, levels)[2].item())
        cost[:] = np.nan
        self.assertEqual(peaks(cost, levels)[2].item(), 0.)

    def test_reversal_and_exits(self):
        z = np.zeros((16, 16))
        s = np.zeros((2, *z.shape, 2))
        s[0, ..., 0] = -.25
        s[1, ..., 1] = .25
        self.assertTrue(orientation(z, z, s).all())
        h = np.zeros_like(z)
        h[:, 8:] = 12.
        active = orientation(h, z, s)
        self.assertFalse(active[:, 7:9].any())
        self.assertFalse(active[-1, 8:].any())
        self.assertTrue(active[:-2, 10:].all())
        self.assertTrue(active[:, :7].all())
        h[:] = np.nan
        self.assertFalse(orientation(h, z, s).any())

    def test_bilinear_single_bad_corner(self):
        z = np.zeros((6, 6))
        s = np.zeros((1, *z.shape, 2))
        s[0, 3, 3, :] = -.6
        active = orientation(z+2., z, s)
        self.assertFalse(active[2:4, 2:4].any())
        self.assertTrue(active[1, 1])


if __name__ == "__main__":
    unittest.main()
