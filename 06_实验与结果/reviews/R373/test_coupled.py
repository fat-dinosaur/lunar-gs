"""合成解析验算。未读取实际场景数据。"""
import itertools
from unittest import TestCase, main
from unittest.mock import patch

from scenes import RIG, cases, make, shifted, joint, linear, r76
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from coupled77_solver import solve


def two(raw, z):
    raw = csr_matrix(raw, dtype=float)
    ids = np.arange(len(z))
    z = np.asarray(z, dtype=float)
    A, total, pairs = linear.ordered(raw, z, ids)
    domain = (total >= .2)[None, :]
    return linear.System(raw, A, total, z, ids, domain, linear.edges(domain),
                         np.unique(pairs, axis=0))


class FiniteSteps(TestCase):
    def test_two_pixel_exact_solution(self):
        model = two([[2/3, 1/3], [1/3, 2/3]], [2., 4.])
        assert_allclose(model.A.toarray(), np.array([[6, 1], [3, 4]])/7)
        h, w = np.array([.5, -.5]), np.ones(2)
        for mode in ("order", "envelope"):
            x, log = solve(model, h, w, mode, .5, 3/14)
            self.assertTrue(log["feasible"])
            assert_allclose(x, [.25, -.25], atol=1e-9)
            self.assertAlmostEqual(float(np.diff(model.A@(model.z+x))[0]), 9/14)
        # 同样的邻边更偏向高可信一侧，仍不允许反方向移动。
        x, _ = solve(model, h, np.array([4., 1.]), "envelope", .5, 3/14)
        assert_allclose(x, [.4, -.1], atol=1e-9)

    def test_permutation_bound(self):
        rng = np.random.default_rng(373)
        # 对 4 核、5 像素显式枚举所有排列，对照下包络和双向约束。
        for _ in range(12):
            a = rng.uniform(.08, .97, (5, 4))
            z = np.sort(rng.uniform(2, 2.1, 4))
            model = two(a, z)
            x = rng.uniform(-.10, .10, 4)
            all_depths = []
            for seq in itertools.permutations(range(4)):
                choices = a[:, seq]
                T = np.column_stack((np.ones(5), np.cumprod(1-choices[:, :-1], axis=1)))
                mass = choices*T
                all_depths.append((mass @ (z+x)[list(seq)])/mass.sum(1))
            exact = model.active_order(x) @ (z+x)
            assert_allclose(exact, np.min(all_depths, axis=0), atol=1e-12, rtol=0)
            actual = -np.diff(exact-model.A@z)
            self.assertTrue((np.r_[actual, -actual] <= model.bounds(x)+1e-12).all())

    def test_opposite_sign(self):
        # 固定平面屏幕权可由两个同心核实现，邻点衰减到 0.4。
        sx = np.sqrt(1/(2*np.log(2.5))-.3)
        src = make([[92, 28]]*2, [2., 2.03], .5, sx)
        a = joint.update(RIG, src, [.1, 0], [1, 1], mode="independent")
        model = linear.system(RIG, src)
        self.assertEqual(a.report["overlap_inversions"], 1)
        p = 28*RIG.width+92
        assert_allclose(model.A[[p, p+1]].toarray()[:, 0], [2/3, 5/9], atol=1e-12)
        prediction = model.A@a.delta_m
        change = (a.after[0]["z"]-a.before[0]["z"]).ravel()
        self.assertAlmostEqual(prediction[p]-prediction[p+1], .1/9)
        self.assertAlmostEqual(change[p]-change[p+1], -.04/9)
        self.assertLess(a.report["resort_error_m"], 1e-10)

    def test_identical_rows_and_null_direction(self):
        model = two([[.5, .5], [.5, .5]], [2, 2.1])
        x = np.array([.02, -.04])
        assert_allclose(model.A@x, 0, atol=1e-12)
        assert_allclose(model.bounds(x), 0, atol=1e-12)
        self.assertGreater(abs(np.diff(x)[0]), .05)
        # 所有核一起移错时任何高差门都不能发现共同偏差。
        assert_allclose(model.A@np.full(2, .06), .06, atol=1e-12)

    def test_support_threshold(self):
        # 透射定义不变，只有支持下限发生一次跨越。
        a = 1/255
        z = np.array([1., 3.])
        first = two([[a, a]], z)
        second = two([[0., a]], z)
        self.assertGreater(float(((second.A-first.A)@z)[0]), 1.)
        self.assertFalse(first.domain.any())

    def test_jacobian_within_order_and_convexity(self):
        _, (src, _, _, _, _) = next(cases())
        model = linear.system(RIG, src)
        rng = np.random.default_rng(373)
        direction = rng.uniform(-1, 1, len(model.z))
        eps = 1e-5
        views = [r76.views(RIG, shifted(src, sign*eps*direction))[0]["z"].ravel()
                 for sign in (1, -1)]
        derivative = (views[0]-views[1])/(2*eps)
        assert_allclose(derivative, model.A@direction, atol=1e-7, rtol=0)
        for _ in range(5):
            x, y = rng.uniform(-.12, .12, (2, len(direction)))
            self.assertTrue(np.all(model.bounds(.4*x+.6*y) <=
                                   .4*model.bounds(x)+.6*model.bounds(y)+1e-12))

    def test_scale_backtracking_and_rollback(self):
        src = make([[75.5, 27.5]], [2.])
        src["quat"][0] = [1., 0., 0., 0.]
        src["scale"][0] = [.222, .004, .006]
        limited = joint.update(RIG, src, [.12], [1.])
        self.assertTrue(0 < limited.report["fraction"] < 1)
        self.assertIn("scale", limited.report["trials"][0]["failure"])
        src["scale"][0, 0] = float(np.float32(np.exp(-1.5)))
        reverted = joint.update(RIG, src, [.12], [1.])
        self.assertEqual(reverted.report["fraction"], 0.)
        for k in src:
            assert_array_equal(src[k], reverted.state[k])

    def test_bad_input_and_visibility(self):
        src = make([[90, 20], [120, 30]], [2., 2.1])
        a = joint.update(RIG, src, [np.nan, .04], [1, 0])
        assert_array_equal(a.delta_m, 0.)
        with self.assertRaises(ValueError):
            joint.update(RIG, src, [0, .08], [-1, 0])
        with self.assertRaises(ValueError):
            joint.update(RIG, src, [0], [1])
        before = r76.views(RIG, src)
        before[0]["z"][0, 0] = np.nan
        with patch.object(r76, "views", return_value=before), self.assertRaises(ValueError):
            joint.update(RIG, src, [.04, .08], [1, 1])
        q = joint.from_disparity(RIG, src, np.array([-1., -200.]))
        self.assertAlmostEqual(q[0], 120/59-2)
        self.assertTrue(np.isnan(q[1]))

    def test_raw_coverage_and_fallback(self):
        src = make([[100, 24]], [2.])
        z = src["xyz"][:, 2]
        original = r76.views(RIG, src)
        model = linear.system(RIG, src)
        moved = shifted(src, np.array([.03]))
        fake = r76.views(RIG, moved)
        fake[0]["alpha"][24, 100] = 0.
        with patch.object(r76, "views", return_value=fake):
            _, failure, _ = joint._evaluate(RIG, src, model, original, moved,
                                             np.array([.03]), "envelope", .004, .12)
            self.assertIn("coverage", failure)
        assert_array_equal(z, [2.])

    def test_common_moment_is_preserved(self):
        _, (src, h, w, _, _) = next(cases())
        result = joint.update(RIG, src, h, w)
        a, C = r76.project(RIG, src)
        b, C1 = r76.project(RIG, result.state)
        assert_allclose(b[:, :2], a[:, :2], atol=1e-10)
        assert_allclose(C1, C, atol=1e-10)
        assert_allclose(b[:, 2]-a[:, 2], result.delta_px, atol=1e-10)
        self.assertGreater(np.max(abs(result.state["scale"]-src["scale"])), 1e-6)
        self.assertGreater(np.max(abs(result.state["quat"]-src["quat"])), 1e-6)
        for key in ("id", "parent", "born", "alpha", "gray"):
            assert_array_equal(result.state[key], src[key])
        self.assertLessEqual(result.report["max_edge_m"], .004+joint.EPS)
        self.assertLessEqual(result.report["max_second_m"], .008+joint.EPS)
        self.assertLessEqual(result.report["max_edge_m"], result.report["certified_m"]+joint.EPS)

    def test_conditional_disparity_is_not_center_z(self):
        src = make([[96, 28]], [2.], slope=(.2, 0.))
        q, cov = r76.project(RIG, src)
        obs = r76.views(RIG, src)[0]["z"]
        slope = np.linalg.solve(cov[0, :2, :2], cov[0, :2, 2])
        self.assertAlmostEqual(slope[0], .2)
        self.assertAlmostEqual(obs[28, 97], 2.)
        self.assertAlmostEqual(q[0, 2]+slope[0], 60.2)
        self.assertAlmostEqual(120/obs[28, 97], 60.)

    def test_disjoint_and_crossing(self):
        for name, (src, h, w, _, _) in cases():
            if name not in ("crossing", "disjoint_visible", "occlusion"):
                continue
            updates = {k: joint.update(RIG, src, h, w, mode=k)
                       for k in ("order", "global", "envelope", "replay")}
            u = updates["envelope"]
            if name == "crossing":
                self.assertGreater(u.delta_m[0], updates["order"].delta_m[0])
                self.assertLess(u.delta_m[0], updates["replay"].delta_m[0])
                self.assertGreater(updates["replay"].report["certified_m"], .004)
                self.assertLess(updates["replay"].report["max_edge_m"], .004)
            if name == "disjoint_visible":
                self.assertGreater(u.report["left_edges"], 0)
                self.assertEqual(u.report["overlap_pairs"], 0)
                self.assertAlmostEqual(u.delta_m[0], .08)
                self.assertLess(updates["global"].delta_m[0], .011)
            if name == "occlusion":
                assert_array_equal(u.eligible, [True, False, False, False, False])
                self.assertEqual(updates["global"].report["moved"], 0)
                self.assertEqual(u.report["moved"], 1)


if __name__ == "__main__":
    main(verbosity=2)
