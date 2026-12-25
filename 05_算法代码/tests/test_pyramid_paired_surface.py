"""Synthetic unit checks. No study terrain, truth or experiment files required."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lunargs import paired_surface as ps


class TestPairedSurface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        y, x = np.mgrid[:22, :28]
        field = .32 + .035 * np.sin(.65*x) + .025*np.cos(.33*y)
        cls.images = np.stack((field, np.roll(field, -1, axis=1)))
        cls.angles = (-16., 16.)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def state(self):
        return ps._initialize(self.images, self.angles, .5, 11, ps.pyramid._Options())

    def test_cubic_exact_ramp_and_variance(self):
        u = torch.tensor([[2.0, 5.42, 8.5]], dtype=torch.float64, requires_grad=True)
        value, gain = ps._cubic(torch.arange(12, dtype=u.dtype)[None], u)
        torch.testing.assert_close(value, u)
        var = sum(ps._cubic(v[None], u)[0].square() for v in torch.eye(12, dtype=u.dtype))
        torch.testing.assert_close(gain, var)
        torch.testing.assert_close(torch.autograd.grad(value.sum(), u)[0], torch.ones_like(u))

    def test_pair_physical_sign_and_swap(self):
        state = self.state()
        a = np.deg2rad(16.)
        x = torch.arange(28, dtype=torch.float64) - 13.5
        z = torch.zeros_like(state.initial, dtype=x.dtype, requires_grad=True)
        # Ground brightness ramp at a constant +1.25 pitch elevation.
        ramp = .3 + .006*x/np.cos(a)
        offset = .006*1.25*np.tan(a)
        data = torch.stack([ramp-offset, ramp+offset])[:, None].expand(-1, 22, -1)
        from dataclasses import replace
        state = replace(state, images=data, sigma=state.sigma*0)
        self.assertLess(ps._pair(z+1.25, state).item(), 1.e-28)
        grad, = torch.autograd.grad(ps._pair(z, state), z)
        self.assertTrue((grad[:, state.ground] < 0).all())
        self.assertEqual(grad[:, ~state.ground].count_nonzero(), 0)
        swap = replace(state, images=data.flip(0), angles=state.angles[::-1])
        torch.testing.assert_close(ps._pair(z, state), ps._pair(z, swap))

    def test_fixed_support_and_extremes(self):
        state = self.state()
        self.assertTrue(torch.equal(state.sensor, state.sensor.flip(1)))
        self.assertTrue(torch.equal(state.ground, state.ground.flip(0)))
        for sign in (-1, 1):
            self.assertTrue(torch.isfinite(ps._pair(torch.full_like(state.initial,
                                                                     sign*state.maximum), state)))
        with self.assertRaises(ValueError):
            ps._support(8, 8, self.angles, 6, .65)

    def test_joint_gradient_is_average_at_identical_state(self):
        state = self.state()
        z = state.initial.clone().requires_grad_()
        g = state.gray.clone().requires_grad_()
        render = ps.pyramid._Splat(*z.shape, state.angles, state.opt)
        grads = {}
        for arm in ps.MODES:
            loss = ps._objective(z, g, state, arm, render)
            grads[arm] = torch.autograd.grad(loss, (z, g), allow_unused=True)
        self.assertIsNone(grads["geometry"][1])
        self.assertGreater((grads["gaussian"][0] - grads["geometry"][0]).norm(), 0.)
        torch.testing.assert_close(grads["joint"][0], .5*(grads["geometry"][0] +
                                                           grads["gaussian"][0]), atol=2.e-11, rtol=1.e-5)
        torch.testing.assert_close(grads["joint"][1], .5*grads["gaussian"][1])

    def test_solver_isolation_and_matched_initialization(self):
        state = self.state()
        initial = state.initial.clone()
        with patch.object(ps.pyramid, "_Splat", side_effect=AssertionError("unexpected splat")):
            _, gray = ps._optimize(state, "geometry", 3)
            self.assertTrue(torch.equal(state.gray, gray))
        with patch.object(ps, "_pair", side_effect=AssertionError("unexpected geometry branch")):
            ps._optimize(state, "gaussian", 3)
        self.assertTrue(torch.equal(state.initial, initial))
        outputs = [ps.fit_scene(self.images, self.angles, .5, mode=mode, steps=0)
                   for mode in ps.MODES]
        for row in outputs:
            for name in row:
                np.testing.assert_array_equal(row[name], outputs[0][name])
            np.testing.assert_array_equal(row["centers_m"], row["init_m"])
            np.testing.assert_array_equal(row["mean_m"], row["init_mean_m"])

    def test_repeat_and_validation(self):
        images = self.images.copy()
        one = ps.fit_scene(images, self.angles, .5, steps=3)
        with torch.no_grad():
            two = ps.fit_scene(images, self.angles, .5, steps=3)
        np.testing.assert_array_equal(images, self.images)
        for key in one:
            np.testing.assert_array_equal(one[key], two[key])
        self.assertGreater(np.abs(one["centers_m"]-one["init_m"]).max(), 0)
        self.assertLessEqual(np.abs(one["centers_m"]).max(), 3.)
        for data, a, d in [(images[:1], self.angles, .5), (images, (1., 1.), .5),
                           (images, self.angles, 0.), (images*np.nan, self.angles, .5),
                           (images+1, self.angles, .5)]:
            with self.assertRaises(ValueError):
                ps.fit_scene(data, a, d, steps=0)
        for options in (dict(mode="invalid"), dict(steps=-1), dict(seed=True), dict(noise_sd=-1),
                        dict(device="cuda")):
            with self.assertRaises(ValueError):
                ps.fit_scene(images, self.angles, .5, **options)


if __name__ == "__main__":
    unittest.main()
