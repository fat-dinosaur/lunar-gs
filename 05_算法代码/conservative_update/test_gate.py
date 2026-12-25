import unittest
import numpy as np
if __package__:
    from .gate import _bin, _detector, conservative_update, feasible, restrict, R
else:
    from gate import _bin, _detector, conservative_update, feasible, restrict, R


def ramp(n=31, b=1.25):
    y, x = np.indices((n, n))
    s = np.array([[-.31, -.17], [.16, .13]])
    data = np.array([.12+.003*(x-ax*b/2)+.005*(y-ay*b/2) for ax, ay in s])
    return data, np.zeros_like(x, dtype=float), s


class GateTests(unittest.TestCase):
    def test_continuous_ramp_and_step_types(self):
        for sign in (1, -1):
            im, z, s = ramp(b=sign*1.25)
            zone = np.s_[6:-6, 6:-6]
            band = feasible(im, z, s)
            self.assertTrue((band["lower_m"][zone] <= sign*1.25).all())
            self.assertTrue((band["upper_m"][zone] >= sign*1.25).all())
            for value, action in ((.625, "accepted"), (2.5, "shrunk"), (-1., "kept")):
                result = restrict(band, z+sign*value)
                self.assertTrue(result[action][zone].all())
                self.assertTrue((abs(result["residual_m"][zone]-sign*1.25) <= 1.25).all())
            self.assertTrue(np.array_equal(im, ramp(b=sign*1.25)[0]))

    def test_arbitrary_data_dependent_proposal(self):
        rng = np.random.default_rng(643)
        n = 10000
        truth = rng.uniform(-6, 6, n)
        lower = truth-rng.exponential(size=n)
        upper = truth+rng.exponential(size=n)
        band = dict(init_m=np.zeros(n), lower_m=lower, upper_m=upper)
        candidate = rng.normal(size=n)*5+truth+lower-upper
        step = restrict(band, candidate)["delta_m"]
        self.assertTrue((abs(step) <= 2.5).all())
        np.testing.assert_allclose(abs(truth)-abs(truth-step), abs(step), atol=1e-14)
        self.assertTrue(((truth-step)**2 <= truth**2-step**2+1.e-13).all())

    def test_null_and_equal_geometry(self):
        im, z, s = ramp()
        y, x = np.indices(z.shape)
        null = np.stack([np.sin(y*.81)]*2)
        rays = s.copy()
        rays[:, 1] = 0.
        for views, slopes in ((null, rays), (im, np.repeat(s[:1], 2, axis=0))):
            self.assertTrue(conservative_update(views, z, z+1, slopes)["kept"].all())

    def test_missing_empty_and_occluded(self):
        im, z, s = ramp()
        im[0, 16, 15] = np.nan
        z[10, 13] = np.nan
        c = z+1.
        c[24, 9] = np.nan
        out = conservative_update(im, z, c, s)
        self.assertFalse(out["support"][15, 15])
        self.assertTrue(np.isnan(out["residual_m"][10, 13]))
        self.assertEqual(out["residual_m"][24, 9], 0.)
        self.assertTrue(out["kept"][15, 15])
        empty = conservative_update(np.stack([0*z, 0*z+1]), z, c, s)
        self.assertTrue(empty["kept"].all())
        self.assertTrue(np.isnan(empty["lower_m"]).all())
        z[:, 16:] += 15
        self.assertTrue(feasible(im, z, s)["veto"][:, 15:17].all())

    def test_bin_derivative_bound_across_interpolation_knots(self):
        from scipy.ndimage import map_coordinates
        rng = np.random.default_rng(806)
        im = rng.normal(size=(31, 29))
        x, y = rng.uniform(5., 24., (2, 1000))
        a = np.array([6.2, -7.8])
        _, detector = _detector(im)
        value, bound, _, valid = _bin(detector, x, y, a, abs(a))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(value, map_coordinates(im, [y, x], order=1))
        for t in np.linspace(-R, R, 17):
            sample = map_coordinates(im, [y+t*a[1], x+t*a[0]], order=1)
            self.assertTrue((abs(sample-value) <= bound+1.e-12).all())

    def test_full_tile_chunking_swap_and_reuse(self):
        im, z, s = ramp(97)
        c = z+1.
        a = conservative_update(im, z, c, s)
        b = conservative_update(im[::-1], z, c, s[::-1])
        np.testing.assert_array_equal(a["residual_m"], b["residual_m"])
        self.assertTrue(a["accepted"][8:-8, 8:-8].all())
        np.testing.assert_array_equal(a["lower_m"], restrict(a, z-1)["lower_m"])

    def test_shapes(self):
        im, z, s = ramp()
        for bad in (s*100, s[:1], s*np.nan):
            with self.assertRaises(ValueError):
                feasible(im, z, bad)
        with self.assertRaises(ValueError):
            conservative_update(im, z, z[1:], s)


if __name__ == "__main__":
    unittest.main()
