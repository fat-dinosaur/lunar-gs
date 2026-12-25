"""Public CPU tests: geometry, differentiability, controls and reference values."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oblique_control import refine, render
from oblique_control.project import FORWARD
from anisotropic_control import render as horizontal
from relief_update import refine as original
from synthetic import Scene, GRID, CROP, G, unit

INNER = np.s_[:, 9:-9, 9:-9]


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = torch.meshgrid(*[torch.arange(-13., 14., dtype=torch.double)]*2, indexing="ij")
        cls.x, cls.y = x, y
        cls.gray = .46+.17*torch.cos(.84*x-.53*y)
        cls.z = .73+.18*torch.sin(.33*x+.17*y)
        cls.s = np.stack((-.36*unit(33.37), .21*unit(76)))

    def test_signed_axes(self):
        s = np.array([[-.36, 0.], [.21, 0.]])
        for axis in (0, 1):
            h = self.z if not axis else self.z.T
            c = self.gray if not axis else self.gray.T
            ref = horizontal(h, c, s)[0]
            if axis:
                ref = ref.transpose(1, 2)
            for m in ("line", "direct"):
                frame, _ = render(self.z, self.gray, s[:, ::-1] if axis else s, method=m)
                torch.testing.assert_close(frame[INNER], ref[INNER], rtol=0., atol=2.e-12)

    def test_polynomial_null(self):
        e = unit(33.37)
        s = np.stack((-.36*e, .21*e))
        v = (-self.x*e[1]+self.y*e[0])/18
        c = .45+.2*v+.1*v*v-.06*v.pow(5)
        h = self.z.clone().requires_grad_()
        out = render(h, c, s)[0]
        a = out[INNER]
        grad = torch.autograd.grad(a.square().sum(), h)[0]
        self.assertLess(float(grad.abs().max()), 1.e-11)
        torch.testing.assert_close(a, render(h+.3*self.gray, c, s)[0][INNER],
                                   atol=5.e-13, rtol=0.)

    def test_tangent_and_swap(self):
        for m in FORWARD:
            def model(x):
                return render(x, self.gray, self.s, method=m)[0]
            value, jac = torch.autograd.functional.jvp(model, self.z, self.gray)
            v = self.gray*1.e-5
            fd = (model(self.z+v)-model(self.z-v))/2.e-5
            self.assertGreater(float(jac[INNER].abs().max()), 1.e-4)
            torch.testing.assert_close(jac[INNER], fd[INNER], atol=1.e-8, rtol=0.)
            torch.testing.assert_close(render(self.z, self.gray, self.s[::-1], method=m)[0],
                                       value.flip(0), atol=1.e-12, rtol=0.)

    def test_zero_and_limits(self):
        s = self.s.copy()
        s[0] = 0.
        for m in ("direct", "line"):
            a, _ = render(self.z, self.gray, s, method=m)
            b, _ = render(-self.z, self.gray, s, method=m)
            torch.testing.assert_close(a[0], b[0], rtol=0., atol=0.)
            self.assertGreater(float((a[1]-b[1]).abs().max()), .001)
        with self.assertRaises(ValueError):
            render(self.z, self.gray, np.ones((2, 2)))
        with self.assertRaises(ValueError):
            render(self.z, self.gray, np.zeros((2, 27, 27, 2)))
        with self.assertRaises(ValueError):
            refine(np.stack([self.gray.numpy()]*2), self.z.numpy(), s, device="cuda")

    def test_control(self):
        data = np.stack([self.gray.numpy(), self.gray.numpy()**1.2])
        args = data, self.z.numpy(), self.s
        a = original(*args, steps=6, max_abs_m=14.)
        b = refine(*args, method="legacy", steps=6)
        for k in ("init_m", "valid", "residual_m", "gain", "bias"):
            np.testing.assert_array_equal(a[k], b[k])
        for m in ("line", "direct", "inverse"):
            out = refine(*args, steps=0, method=m)
            np.testing.assert_array_equal(out["residual_m"], args[1])
        with self.assertRaises(TypeError):
            refine(*args, truth=self.z)


class TestReference(unittest.TestCase):
    def test_inverse_axis_derivative(self):
        from study import diagnostics
        from relief_inverse import relief_inverse as inv
        for angle in ("0", "90", "33.37"):
            a = Scene(99, angle, "rich")
            h, c, v = a.fields()
            ref = a.reference()
            row = diagnostics("inverse", a.s, h, c, v, ref)
            def sample(hh):
                query = GRID[None]+18.+hh[None, :, :, None]*a.s[:, None, None]/G
                frames = torch.tensor(ref[0])
                q = torch.tensor(query).view(2, -1, 2)
                both = inv._pull(frames, q, "sinc").view(2, 37, 37)
                return (both[0]-both[1])[CROP].numpy()
            fd = (sample(h+1.e-5*v)-sample(h-1.e-5*v))/2.e-5
            self.assertAlmostEqual(row["model_rms"], float(np.sqrt(np.mean(fd**2))), places=9)

    def test_uniform_derivative(self):
        scene = Scene(99, "skew", "tilt")
        scene.l[:] = 0.
        scene.psi = 0.
        _, jac, _, _, _ = scene.affine()
        fd = (scene.affine(1.e-5)[0]-scene.affine(-1.e-5)[0])/2.e-5
        np.testing.assert_allclose(jac, fd, atol=1.e-9, rtol=0.)

    def test_relative_vs_absolute(self):
        a = Scene(99, "skew", "low")
        _, jac, pair, dp, _ = a.reference()
        self.assertGreater(abs(jac).max(), .001)
        self.assertLess(abs(pair).max()+abs(dp).max(), 1.e-12)
        b = Scene(99, "33.37", "low")
        self.assertLess(abs(b.reference()[1]).max(), 1.e-12)

    def test_fold(self):
        a = Scene(99, "45", "fold")
        low, _, _, _, mask = a.fold()
        high = a.fold(12)[0]
        self.assertTrue(mask[INNER].any())
        self.assertLess(np.sqrt(np.mean((low-high)[INNER]**2)), .006)
        for s in a.s:
            r, _ = a.intersections(GRID, s)
            np.testing.assert_allclose(r+a.q(r)[..., None]*s, GRID, atol=1.e-11)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
