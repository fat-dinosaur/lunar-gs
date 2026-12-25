"""独立的直接判别、手算与有限差分自检。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from layers import (C, compose, decide, disks, extract, geometry, level_set,
                    lift, single_view, support)
from pilot import H, R, SCALE, camera, exact, radial


def contains(bands, grid):
    return np.array([any(l <= x <= u for l, u in bands) for x in grid])


class TestRay(unittest.TestCase):
    def test_intro(self):
        z, w = compose([-17, -10], [.5, .4])
        assert_allclose(w, [.4, .3])
        self.assertAlmostEqual(1 - w.sum(), .30)
        self.assertAlmostEqual(single_view(z, w)["mean"], -13)
        self.assertEqual(single_view(z, w)["median"], -10)

    def test_invalid_and_opaque(self):
        with self.assertRaises(ValueError):
            compose([1], [1.1])
        for h, a in (([], []), ([0], [0.01])):
            z, w = compose(h, a)
            self.assertTrue(np.isnan(single_view(z, w)["mean"]))
            self.assertEqual(extract(z, w, [(0, 1)], True)[1], "thin")
        assert_allclose(compose([2, 1], [1., .99])[1], [1, 0])

    def test_weight_derivative(self):
        d = np.array([10., 15., 20.])
        alpha = np.array([.4, .3, .85])
        def mean(a):
            w = compose(-d, a)[1]
            return w @ d / w.sum()
        w = compose(-d, alpha)[1]
        residual = d - mean(alpha)
        for k, delta in enumerate(np.eye(3)*1e-5):
            T = np.prod(1 - alpha[:k])
            tail = w[k+1:] @ residual[k+1:] / (1-alpha[k])
            predicted = (T*residual[k] - tail) / w.sum()
            numerical = (mean(alpha + delta) - mean(alpha - delta)) / 2e-5
            self.assertAlmostEqual(predicted, numerical, places=7)

    def test_split(self):
        original = compose([2, 0], [.36, .5])
        split = compose([2, 2, 0], [.2, .2, .5])
        self.assertAlmostEqual(original[1][0], split[1][:2].sum())
        self.assertNotEqual(single_view(*original)["peak"], single_view(*split)["peak"])
        self.assertEqual(extract(*original, [(1.8, 2.1)], True),
                         extract(*split, [(1.8, 2.1)], True))

    def test_oblique_lift(self):
        B, c = camera(.3, -.4)
        b, pixel = np.array([2., 1.]), np.array([31., -2.])
        a, t = lift(pixel, B, c, b)
        B2, c2 = camera(.4, .5)
        g = B2 @ t + c2
        for z in [-3, 1, 4]:
            assert_allclose(B @ (a + t*z) + c*z + b, pixel)
            assert_allclose(B2 @ (a + t*z) + c2*z, B2 @ a + g*z)
        assert_allclose(B @ t + c, 0, atol=1e-12)

    def test_pushbroom_remainder(self):
        xy = np.array([[40., 40.], [-40., 40.]])
        z = np.array([8., -8.])
        B, c = camera(np.pi/4, .40)
        e = exact(xy, z, B, c) - (xy @ B.T + z[:, None]*c)
        self.assertLessEqual(np.max(abs(e)), SCALE*40*np.sqrt(2)*8/(H-8) + 1e-12)

    def test_radial_gradient(self):
        center = np.array([0., 0., R + H])
        u = np.array([.6, 0., -.8])
        def height(d):
            p = center + u*d
            return radial(p[:2], p[2] - R)
        d, step = 60000., .1
        p = center + d*u
        self.assertAlmostEqual((height(d + step) - height(d - step))/(2*step),
                               p @ u / np.linalg.norm(p), places=7)


class TestSets(unittest.TestCase):
    def test_closed_endpoints(self):
        self.assertEqual(level_set([(0, 1, .5), (1, 2, .5)], 1), [(1, 1)])
        self.assertEqual(disks(np.array([1., 0]), [np.array([1, C.epsilon])]), [(1., 1.)])
        self.assertEqual(disks(np.zeros(2), [np.zeros(2)]), [(C.lo, C.hi)])
        self.assertEqual(disks(np.zeros(2), [np.ones(2)]), [])

    def test_one_vote_per_view(self):
        gradients = np.tile([1., 0.], (4, 1))
        peaks = [[np.zeros(2)]*4, [np.zeros(2)], [], []]
        self.assertEqual(geometry(gradients, peaks), ([], True))
        peaks[2] = [np.zeros(2)]
        bands, strong = geometry(gradients, peaks)
        self.assertTrue(strong and len(bands) == 1)
        gradients[1:3] = 0
        self.assertFalse(geometry(gradients, peaks)[1])

    def test_reference_scan(self):
        rng = np.random.default_rng(303)
        grid = np.linspace(-8, 8, 2001)
        for _ in range(24):
            g = rng.uniform(-.8, .8, (4, 2))
            offsets = [np.array([v*2 + rng.normal(0, .08, 2), -v]) for v in g]
            bands, _ = geometry(g, offsets)
            votes = np.zeros(len(grid))
            for v, peaks in zip(g, offsets):
                distance = np.linalg.norm(grid[:, None, None]*v - peaks, axis=2)
                votes += np.min(distance, axis=1) <= C.epsilon
            np.testing.assert_array_equal(contains(bands, grid), votes >= 3)

    def test_perturbation_inclusion(self):
        rng = np.random.default_rng(101)
        grid = np.linspace(-2, 2, 801)
        for _ in range(30):
            z = rng.uniform(-1, 1, 10)
            p, q = rng.dirichlet(np.ones(10), 2)
            z_new = z + rng.uniform(-C.shift, C.shift, len(z))
            p_new = (1-C.variation)*p + C.variation*q
            core = support(z, p, C.radius-C.shift, C.mass+C.variation)
            outer = support(z, p, C.radius+C.shift, C.mass-C.variation)
            direct = (np.abs(grid[:, None] - z_new) <= C.radius) @ p_new >= C.mass
            self.assertTrue(np.all(~contains(core, grid) | direct))
            self.assertTrue(np.all(~direct | contains(outer, grid)))

    def test_minimax_and_abstention(self):
        core = [(-.3, -.1), (.2, .3)]
        value, status, r = decide(core, [(-.4, .4)], C.budget)
        self.assertEqual((status, value, r), ("ok", -.1, .5))
        self.assertEqual(decide(core, [(-1, 1)], C.budget)[1], "wide")
        self.assertEqual(decide([], [], C.budget)[1], "conflict")
        self.assertEqual(decide([], [(0, .2)], C.budget)[1], "fragile")

    def test_identical_data_distinct_truth(self):
        g = np.tile([.8, 0.], (4, 1))
        peaks = [[np.zeros(2), 2*v] for v in g]
        bands, strong = geometry(g, peaks)
        self.assertTrue(strong and len(bands) == 2)
        z, w = compose([2, 0], [.5, 1.])
        self.assertEqual(extract(z, w, bands, strong)[1], "wide")
        # 仅改不透明度时会选上层。像面匹配仍不能排除真实地表在 0 m。
        z, w = compose([2, 0], [.95, 1.])
        self.assertAlmostEqual(extract(z, w, bands, strong)[0], 2.)


if __name__ == "__main__":
    unittest.main()
