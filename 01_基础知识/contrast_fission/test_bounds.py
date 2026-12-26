"""Independent algebraic, geometric and simulated diagnostics for E025."""
import unittest
import verify  # Sets process-only thread limits before importing NumPy.
from math import sqrt, pi
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm
import bounds as cf


class TestFission(unittest.TestCase):
    def test_geometry(self):
        n = 7
        B, G, ops = cf.grid(n)
        for A in ops:
            np.testing.assert_allclose(A @ B, 0, atol=2e-14)
        self.assertGreater(np.linalg.norm(G @ B), 1.)
        u = lambda j: np.cos(np.arange(0.5, n)*pi*j/n)*sqrt(2/n)
        E = np.column_stack([np.kron(u(i), u(n-i)) for i in range(1, n)])
        np.testing.assert_allclose(E.T @ E, np.eye(n-1), atol=2e-14)
        np.testing.assert_allclose(B.T @ E, 0., atol=2e-14)
        for A, s in zip(ops, (1/n**2, 2/(n*(n-1)))):
            np.testing.assert_allclose(A.T @ (A @ E), s*E, atol=1e-14)

    def test_arbitrary_base_signed_weights(self):
        # Base and final weights depend on both halves, including V.
        rng = np.random.default_rng(250426)
        B, _, ops = cf.grid(4)
        for tau in (0.17, 1., 3.2):
            x, L = rng.standard_normal(16), rng.standard_normal((16, 2))
            xi, z = rng.standard_normal((2, 2))
            y = x+B @ rng.standard_normal(3)+L @ xi
            T, V = cf.fission(y, L, z, tau)
            np.testing.assert_allclose((T+tau*tau*V)/(1+tau*tau), y, atol=2e-14)
            D = np.column_stack((T, np.sin(T), np.tanh(T)))
            b = np.tanh(V*y)+np.cos(T)
            alpha = D.T @ V / 16
            ad, U, H = cf.prepare(ops, D, L)
            a = cf.scores(ops, ad, V, b)
            estimate = 2*a @ alpha - alpha @ (H @ alpha).T
            real = np.array([np.linalg.norm(A @ (x-b))**2 -
                             np.linalg.norm(A @ (x-b-D @ alpha))**2 for A in ops])
            np.testing.assert_allclose(estimate-real, 2*(alpha @ U) @ (xi-z/tau),
                                       rtol=2e-11, atol=2e-11)

    def test_rank_and_ties(self):
        self.assertEqual(cf.order_index(999, 0.05), 950)
        self.assertEqual(cf.order_index(19, 0.05), 19)
        W = np.array([[1., 0.], [1., 0.]])
        sims = np.column_stack((np.arange(1., 1000.), np.zeros(999)))
        self.assertEqual(cf.joint(W, sims), 950.)
        self.assertTrue(np.isinf(cf.joint(W, sims[:18])))
        self.assertEqual(cf.joint(W, np.ones_like(sims)), 1.)
        with self.assertRaises(ValueError):
            cf.joint(W, sims, cap=-1.)

    def test_zero_and_tiny_rows(self):
        weights, U = np.eye(3), np.zeros((2, 3, 2))
        self.assertEqual(cf.radius(U, weights, 1., "one").shape, (2, 3))
        self.assertTrue(np.all(cf.radius(U, weights, 1., "two") == 0))
        U[0, 0, 0] = 1e-100
        self.assertEqual(len(cf.normalized(U)), 1)
        self.assertGreater(cf.radius(U, weights, 1., "one")[0, 0], 0.)
        with self.assertRaises(ValueError):
            cf.radius(U, -weights, 1., "one")

    def test_step_and_refusal(self):
        H = np.array([[[4.]], [[0.25]]])
        w = np.ones((1, 1))
        a = np.array([[1.], [0.15]])
        step, lower, index = cf.choose(a, H, w, 0*a)
        self.assertEqual(index, 0)
        self.assertAlmostEqual(step[0], 0.25)
        self.assertTrue(np.all(lower > 0))
        for cost in (np.array([[0.], [0.15]]), np.ones_like(a)*np.inf):
            self.assertEqual(cf.choose(a, H, w, cost)[2], -1)
        self.assertEqual(cf.choose(a, 0*H, w, 0*a)[2], -1)

    def test_mixture_beats_vertices(self):
        H = np.stack((np.eye(2), np.eye(2)))
        w = np.vstack([np.eye(2), [0.5, 0.5]])
        a = np.array([[1., -0.2], [-0.2, 1.]])
        step, lower, i = cf.choose(a, H, w, np.zeros((2, 3)))
        np.testing.assert_allclose(step, [0.4, 0.4])
        self.assertTrue(np.min(lower) > 0 and i == 2)

    def test_angles(self):
        exact = [norm.isf(.05), norm.ppf((1+sqrt(.95))/2),
                 brentq(lambda c: norm.sf(c)+.25*np.exp(-c*c/2)-.05, 1, 3),
                 sqrt(-2*np.log(.05))]
        for (a, g), x in zip([(0., [2*pi]), (0., [pi/2]*4), (pi/2, [3*pi/2]),
                              (2*pi, [])], exact):
            lo, hi = cf.critical2(a, g)
            self.assertLessEqual(lo-1e-12, x)
            self.assertGreaterEqual(hi+1e-12, x)
            self.assertLess(hi-lo, 1e-3)

    def test_union_no_cross_metric_cone(self):
        U = np.array([[[1., 0.], [0., 1.]], [[-1., 0.], [0., -1.]]])
        a, gaps = cf.arcs2(U, cone=True)
        np.testing.assert_allclose([a]+gaps, [pi, pi/2, pi/2])
        a, gaps = cf.arcs2(U, cone=True, signed=True)
        self.assertAlmostEqual(a, 2*pi)
        self.assertEqual(gaps, [])
        a, gaps = cf.arcs2(np.array([[[1., -1.], [-1., 1.]]]), cone=True)
        np.testing.assert_allclose([a]+gaps, [0., pi, pi])
        arc = np.array([[[1., -1.], [1., 1.]]])
        a, gaps = cf.arcs2(arc, cone=True)
        np.testing.assert_allclose([a]+gaps, [pi/2, 3*pi/2])
        a, gaps = cf.arcs2(arc, cone=False)
        self.assertEqual(a, 0.)
        self.assertAlmostEqual(sum(gaps), 2*pi)

    def test_cap_dual(self):
        U = np.array([[[1., 0.], [0., 1.]], [[1., 1.], [0., 0.]]])
        cap, weights = 3., np.array([[0.5, 0.5], [1., 0.]])
        W = cf.normalized(U)
        cost = cf.cap_cost(U, weights, W, cap)
        self.assertAlmostEqual(cost[0, 0], 1/sqrt(2))
        rng = np.random.default_rng(250427)
        g = rng.standard_normal((5000, 2))
        feasible = (np.linalg.norm(g, axis=1) <= cap) & (np.max(g @ W.T, axis=1) <= 1)
        support = np.max((weights @ U) @ g[feasible].T, axis=2)
        self.assertTrue(np.all(cost >= support-1e-13))


class TestMisfit(unittest.TestCase):
    def test_true_pivot(self):
        # The nominal and true physical covariance do not commute.
        L = np.array([[1., 1.], [2., -0.5], [3., -1.]])
        W = np.array([[0.8, -0.2], [-0.2, 1.2]])
        X = np.linalg.cholesky(W)
        for tau in (0.5, 1., 2.):
            T = L @ np.hstack([X, tau*np.eye(2)])
            V = L @ np.hstack([X, -W/tau])
            bad = L @ np.hstack([X, -np.eye(2)/tau])
            np.testing.assert_allclose(V @ T.T, 0., atol=1e-13)
            np.testing.assert_allclose(V @ V.T, L @ (W + W @ W / tau**2) @ L.T, atol=1e-13)
            self.assertGreater(np.linalg.norm(bad @ T.T), 0.5)

    def test_envelope_nominal_limit(self):
        B, ops, pit, L, kernels, weights = verify.check_design()
        D = np.column_stack([K @ pit for K in kernels])
        z = np.array([0.45, -1.2])
        y, tau = pit+L @ np.ones(2), 1.2
        _, V = cf.fission(y, L, z, tau)
        ad, U, _ = cf.prepare(ops, D, L)
        a = cf.scores(ops, ad, V, y/3)
        raw = cf.scores(ops, ad, y, y/3)
        for kind in ("one", "ball"):
            cost = cf.radius(U, weights, tau, kind)
            extra = cf.robust_penalty(U, weights, z, tau, 1., 1., ball=kind == "ball")
            np.testing.assert_allclose(raw @ weights.T-extra, a @ weights.T-cost,
                                       rtol=1e-13, atol=1e-14)
            larger = cf.robust_penalty(U, weights, z, tau, .7, 1.1, ball=kind == "ball")
            self.assertTrue(np.all(larger >= extra-1e-12))

    def test_matrix_envelope(self):
        # Verify over independent Householder grids and random interior matrices.
        rng = np.random.default_rng(250428)
        low, high, c = 0.35, 1.75, 2.1
        for dim in (2, 4):
            for tau in (0.4, 1., 1.5):
                for _ in range(8):
                    u, z = rng.standard_normal((2, dim))
                    lo, hi = cf.robust_bounds(u, z, tau, low, high, c)
                    self.assertLess(hi-lo, 5e-10)
                    v = u / np.linalg.norm(u)
                    w = z-(z @ v)*v
                    w /= np.linalg.norm(w)
                    angle = np.linspace(0., pi, 2001)
                    h = np.linalg.norm(u) * (((low+high)/2+(high-low)*np.cos(angle)/2)[:, None]*v
                                             + ((high-low)*np.sin(angle)/2)[:, None]*w)
                    values = h @ z/tau+c*np.sqrt(h @ u+np.sum(h*h, axis=1)/tau**2)
                    self.assertLessEqual(np.max(values), hi+1e-10)
                    self.assertLess(hi-np.max(values), 4e-5)
                    O, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
                    A = (O * rng.uniform(low, high, dim)) @ O.T
                    atom = u @ A @ z/tau+c*sqrt(u @ (A+A @ A/tau**2) @ u)
                    self.assertLessEqual(atom, hi+1e-10)

    def test_scalar_interior(self):
        f = lambda w: -2.2*w+2*sqrt(w+w*w)
        lo, hi = cf.robust_bounds([1.], [-2.2], 1., 0., 1.5, 2.)
        self.assertGreater(lo, max(f(0.), f(1.5))+0.05)
        ref = -minimize_scalar(lambda s: -f(s), bounds=(0., 1.5), method="bounded").fun
        self.assertAlmostEqual(hi, ref, places=8)
        self.assertEqual(cf.robust_bounds([0.], [1.], 1., 0., 0., 1.), (0., 0.))

    def test_repair_repetitions(self):
        p, rho, n = 256, 0.75, 2500
        rng = np.random.default_rng(verify.SEED+4)
        c = norm.isf(verify.DELTA/4)
        counts = np.zeros(4, dtype=int)
        for _ in range(n):
            y = sqrt(rho)*rng.standard_normal(p)
            z = rng.standard_normal(p)
            d = -(y+z)/np.linalg.norm(y+z)
            raw = d @ y
            nominal = d @ z+c*sqrt(2)
            oracle = rho*(d @ z)+c*sqrt(rho+rho**2)
            scalar = cf.robust_bounds(d, z, 1., 0.7, 1., c, scalar=True)[1]
            matrix = cf.robust_bounds(d, z, 1., 0.7, 1., c)[1]
            self.assertLessEqual(oracle, scalar+1e-11)
            self.assertLessEqual(scalar, matrix+1e-11)
            counts += [raw > nominal, raw > oracle, raw > scalar, raw > matrix]
        print("mistaken/oracle/scalar/matrix at p=256", counts.tolist(), "of", n)
        print("Wilson", [verify.wilson(k, n) for k in counts])
        self.assertLess(abs(counts[0]/n-.4549103993), .05)
        self.assertLess(counts[1]/n, .03)
        self.assertTrue(counts[1] >= counts[2] >= counts[3])


if __name__ == "__main__":
    unittest.main()
