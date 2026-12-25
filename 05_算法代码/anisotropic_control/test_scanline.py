"""Unit tests independent of held-out worlds."""
import unittest
import torch
import numpy as np

from probes import S, probes
from anisotropic_control import refine, render
from relief_update import refine as original
from surface import trace


class Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probes = {(r["condition"], r["method"]): r for r in probes()}
        y, x = np.mgrid[:27, :27]
        cls.data = np.stack([.5+.1*np.sin(.53*(x-a)+.17*y)+.1*np.sin(y)
                             for a in S[:, 0]])
        cls.init = .7*np.cos(.33*x+.42*y)

    def test_planes_and_derivatives(self):
        for name in ("integer", "fractional"):
            self.assertLess(self.probes[name, "line"]["legacy_max"], 1.e-9)
        self.assertLess(self.probes["integer", "sensor"]["legacy_max"], 1.e-9)
        for method in ("legacy", "line", "sensor"):
            row = self.probes["fractional", method]
            self.assertLess(row["fd_max"], 1.e-8)
            self.assertGreater(row["textured_jvp_max"], .001)

    def test_row_null(self):
        for name in ("integer", "fractional", "tilt", "smooth", "gap"):
            for method in ("line", "sensor"):
                row = self.probes[name, method]
                for key in ("null_frame_max", "null_max", "null_vjp_max", "null_jvp_max"):
                    self.assertLess(row[key], 1.e-9)
        self.assertGreater(self.probes["smooth", "legacy"]["null_jvp_max"], 1.e-5)
        self.assertGreater(self.probes["gap", "line"]["empty"], 0)

    def test_reference_intersections(self):
        target = np.array([.25, 1.5, 2.25])
        y, n = trace(np.array([0., 2., 1., 3.]), np.array([0., 2., 5., 7.]), target)
        np.testing.assert_allclose(y, [.25, 5.5, 6.25])
        np.testing.assert_array_equal(n, [1, 3, 1])

    def test_identity_and_missing(self):
        z = self.init.copy()
        z[7, 9] = np.nan
        im = self.data.copy()
        im[1, 14:16, 10] = np.nan
        base = original(im, z, S, steps=12)
        back = refine(im, z, S, method="legacy", steps=12)
        for key in ("residual_m", "init_m", "valid", "gain", "bias"):
            np.testing.assert_array_equal(back[key], base[key])
        for method in ("line", "sensor"):
            r = refine(im, z, S, steps=12, method=method)
            np.testing.assert_array_equal(r["valid"], base["valid"])
            np.testing.assert_array_equal(r["ray_weight"], back["ray_weight"])
            keep = ~r["valid"]
            np.testing.assert_array_equal(r["residual_m"][keep], z[keep])
            self.assertLessEqual(np.nanmax(abs(r["delta_m"])), 2.50001)
            self.assertTrue(np.isfinite(r["fitted"]).all())

    def test_strict_horizontal(self):
        slope = S.copy()
        slope[0, 1] = 1.e-12
        with self.assertRaises(ValueError):
            refine(self.data, self.init, slope, steps=0)
        with self.assertRaises(ValueError):
            render(torch.tensor(self.init), torch.tensor(self.data[0]), slope)
        with self.assertRaises(ValueError):
            refine(self.data, self.init, S, device="cuda")
        with self.assertRaises(TypeError):
            refine(self.data, self.init, S, truth=self.init)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
