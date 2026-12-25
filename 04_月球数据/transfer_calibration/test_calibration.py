"""Synthetic sign, support, fit and decision checks. No camera or image I/O."""
import unittest

from aggregate import gates, stats
from evaluate import check_boxes, load_fit, offsets
from explain import second
from fit import coefficients, joint
from pair2010 import (SPLIT, line_pixels, mismatch, np, profile, relief,
                      single_cpu, sweep_grid, windows)


class Field:
    """Projected sample/line from a fictitious perfectly textured sloping stereo rig."""
    def _pixels(self, view, uv):
        sign = 1 if view == 2 else -1
        x = uv[..., 0]-sign*.08*6
        y = uv[..., 1]+sign*3.5
        return np.sin(.66*x+.021*y*y)+np.cos(.027*x*y-.8*y)+np.sin(.018*x*x-.3*y)


class Synthetic(unittest.TestCase):
    def test_match_sign_and_height(self):
        h, y, x = np.mgrid[-40:41, -24:25, -24:25]
        uv = {i: np.stack([x+(.08 if i == 2 else -.08)*h, y], -1) for i in (2, 3)}
        costs = np.stack([profile(Field(), uv, d) for d in np.arange(-10., 10.25, .5)])
        np.testing.assert_equal(costs.reshape(-1, 25).argmax(0), 13*81+46)
        solution = joint(costs)
        self.assertAlmostEqual(solution["d_px"], -3.5, delta=.02)
        self.assertAlmostEqual(solution["h_median_m"], 6., delta=.02)
        self.assertEqual(solution["d_edge"]+solution["h_edge"], 0)

    def test_windows(self):
        a = np.arange(3*49*49).reshape(3, 49, 49)
        ref = np.array([[a[:, y:y+17, x:x+17].sum((1, 2)) for x in range(0, 33, 8)]
                        for y in range(0, 33, 8)])
        np.testing.assert_equal(windows(a), ref.transpose(2, 0, 1))

    def test_shape(self):
        y, x = np.indices((5, 5))
        h = 1.2*x-2.4*y
        self.assertEqual(relief(h).shape, (30,))
        np.testing.assert_allclose(second(h+3.), 0., atol=1e-12)
        np.testing.assert_allclose(second(x*x+y*y), 8.)
        self.assertAlmostEqual(mismatch(h+8, h-8), 0.)
        self.assertAlmostEqual(mismatch(h, h*0), 3.6)
        self.assertAlmostEqual(mismatch(-h, h), 7.2)
        h[0, 0] = np.nan
        with self.assertRaises(ValueError):
            relief(h)

    def test_fit_and_partition(self):
        load_fit()
        rows = [dict(site=k, status="ok", d_px=1.5+.2*j, line2_px=5120+500*j)
                for k, j in zip(SPLIT["west"], range(-7, 8))]
        fit = coefficients(rows)
        self.assertAlmostEqual(fit["global_px"], 1.5)
        self.assertAlmostEqual(offsets(fit, 6120)["along"], 1.9)
        rows[-1]["site"] = SPLIT["east"][0]
        with self.assertRaises(ValueError):
            coefficients(rows)
        with self.assertRaises(ValueError):
            sweep_grid(None, "outside", {})
        with self.assertRaises(ValueError):
            line_pixels(None, 1, None, 2)

    def test_disjoint(self):
        row = dict(status="ok", split="east")
        for i in (2, 3):
            for axis in ("sample", "line"):
                row[f"{axis}{i}_min"] = 0
                row[f"{axis}{i}_max"] = 10
        with self.assertRaises(ValueError):
            check_boxes([row], [row])
        b = dict(row, sample2_min=12, sample2_max=20, sample3_min=20, sample3_max=30)
        self.assertEqual(check_boxes([row], [b])["2"]["min_clear_px"], 1)

    def test_gates(self):
        data = {label: stats([1.]*12) for label in
                ("flat_vs_raw", "flat_vs_up8", "flat_vs_down8",
                 "mae_flat_minus_stereo", "mae_inverted_minus_stereo")}
        self.assertTrue(all(gates(data, .10).values()))
        self.assertFalse(gates(data, .11)["shape"])
        data["flat_vs_raw"] = stats([.1]*15)
        self.assertFalse(gates(data, .01)["ncc"])
        data["flat_vs_raw"] = stats([1.]*11)
        self.assertFalse(gates(data, .01)["ncc"])
        data["mae_flat_minus_stereo"] = stats([.9]*9+[-.1]*6)
        self.assertFalse(gates(data, .01)["shape"])


if __name__ == "__main__":
    with single_cpu():
        unittest.main()
