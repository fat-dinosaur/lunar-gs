"""Fail-closed controls. No external raster files or kernel data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from primary_reader import PIDS, Window, interpolate
from primary_reader.reader import _decode
from primary_screen import limits, grid, screen, panel, plan_windows
from primary_screen.screen import _sample, _phase, maxima, _decision
from primary_screen.synthetic import Hit, blocks, cameras
from primary_screen.verify import oracle


class Screening(unittest.TestCase):
    def test_all_domains(self):
        intervals = [limits(k) for k in range(-7, 8)]
        self.assertEqual(max(a for a, b in intervals), -2452.25)
        self.assertEqual(min(b for a, b in intervals), 3420.25)
        for k, (a, b) in zip(range(-7, 8), intervals):
            h = grid(k)
            self.assertEqual((h[0], h[-1]), (a, b))
            self.assertTrue(np.all((np.diff(h) > 0) & (np.diff(h) <= .5)))
            self.assertTrue(np.isin(np.arange(np.ceil(a), b, 1.), h).all())
            self.assertEqual(tuple(plan_windows(k, cameras())), PIDS)
        self.assertRaises(ValueError, grid, 8)
        self.assertRaises(ValueError, grid, True)

    def test_peaks_and_endpoints(self):
        self.assertEqual(maxima(np.array([1., 1., .3, np.nan, .7, .4, .9])), ((0, 1), (4, 4), (6, 6)))
        h = np.arange(7.)/2.
        zero = np.zeros((7, 2), np.uint8)
        hi = np.ones((7, 2))
        score = np.repeat(np.array([.1, .2, .99, .965, .995, .2, .1])[:, None], 2, axis=1)
        out = _decision(h, score, hi, score, hi, zero)
        self.assertEqual(len(out[4]), 1)
        self.assertIn("multiple_or_tied_peaks", out[-1])
        flag = zero.copy()
        flag[0] = 4
        self.assertIn("unknown_support", _decision(h, score, hi, score, hi, flag)[-1])

    def test_phase_upper_inequality(self):
        rng = np.random.default_rng(149088)
        x = rng.uniform(-.5, .5, (300, 49))
        y = x*rng.uniform(-1., 1., (300, 1))+rng.normal(0., .05, x.shape)
        r = rng.random(x.shape)*.1
        _, _, upper, sd = _phase(x, y, r, r)
        for _ in range(30):
            a = x+r*rng.uniform(-1., 1., x.shape)
            b = y+r*rng.uniform(-1., 1., x.shape)
            correlation = ((a-a.mean(1, keepdims=True))*(b-b.mean(1, keepdims=True))).mean(1)
            self.assertTrue(np.all(correlation/(a.std(1)*b.std(1)) <= upper))
            self.assertTrue(np.all(np.minimum(a.std(1), b.std(1)) <= sd))

    def test_2d_crossings_and_mask(self):
        # Fractional rows, integer crossings, diagonally off-centre, both signs.
        class Fractional:
            def project(self, e, n, h, *, min_margin):
                u = 309+e+.84*h
                v = 309+n-.027*h
                return Hit(u, v, np.full_like(u, 200.), np.ones_like(u, bool))
        cam = Fractional()
        rng = np.random.default_rng(149091)
        codes = rng.integers(-30000, 30000, (19, 19), dtype=np.int16)
        window = Window(300, 319, 300, 319)
        b = _decode(PIDS[0], window, codes.tobytes(), None)
        x, y = rng.uniform(-4., 4., (2, 30))
        h = np.linspace(-2., 2., 21)[:, None]
        values, radius, flag = _sample(cam, b, x, y, h, (0., 0.))
        self.assertFalse(flag.any())
        for d in np.linspace(-.25, .25, 31):
            p = cam.project(x, y, h+d, min_margin=64.)
            r = interpolate(b, p.sample+.019, p.line-.019, valid=p.valid)
            self.assertTrue(np.all(abs(r.signal-values) <= radius))
        codes[10, 10] = -32768
        b = _decode(PIDS[0], window, codes.tobytes(), None)
        a, _, bad = _sample(cam, b, np.array([0.]), np.array([0.]), np.zeros((1, 1)), (0., 0.))
        self.assertTrue(np.isfinite(a[0, 0]))  # zero-weight missing neighbour
        self.assertEqual(bad[0], 4)  # cell remains unknown

    def test_between_grid(self):
        pair = blocks(6)
        s = screen(6, cameras(), pair)
        self.assertEqual([s.h[a] for a, _ in s.high], [1000.])
        scores, contrast = oracle(6, pair, np.array([0., .25, .5, 1000.]))
        self.assertTrue((scores[[1, 3]] > .9999999).all() and (contrast[[1, 3]] > .003).all())
        self.assertTrue((scores[[0, 2]] < 0).all())
        self.assertIn("separate_cells", s.reasons)
        self.assertTrue(any(a <= .25 <= b for a, b in s.spans))

    def test_reader_masks(self):
        for k, bit in ((2, 0), (3, 1)):
            pair = blocks(k)
            s = screen(k, cameras(), pair)
            self.assertIn("unknown_support", s.reasons)
            self.assertTrue(((s.flags[:, bit] & 2) != 0).any())
            self.assertTrue(s.possible[s.flags[:, bit] != 0].all())
        swapped = {PIDS[0]: pair[PIDS[1]], PIDS[1]: pair[PIDS[0]]}
        self.assertRaises(ValueError, screen, 3, cameras(), swapped)
        self.assertRaises(ValueError, screen, 3, cameras(), pair, shifts=((101., 0.), (0., 0.)))

    def test_registration_veto(self):
        obs = blocks(-4)
        rr = panel(-4, cameras(), obs, [((0., 0.), (0., 0.)), ((-4., 0.), (4., 0.))])
        self.assertEqual([s.status for s in rr.scans], ["conditional_cluster"]*2)
        self.assertEqual([s.h[s.high[0][0]] for s in rr.scans], [12., 0.])
        self.assertEqual(rr.status, "reject")
        self.assertIn("no_shared_interval", rr.reasons)


if __name__ == "__main__":
    unittest.main(verbosity=2)
