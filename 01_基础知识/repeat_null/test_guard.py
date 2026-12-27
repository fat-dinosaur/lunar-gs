"""Synthetic adversaries and direct arithmetic oracles. No sensor input."""
from fractions import Fraction as Q
from itertools import product
import unittest

from guard import box_charge, direction, full, score, witness
from proxy import compute


def truth(x, u):
    return sum(v*v - (v-t)**2 for v, t in zip(x, u, strict=True))


class Algebra(unittest.TestCase):
    def test_scalar_endpoints_and_joint_rank(self):
        # Direct oracle: enumerate the two endpoints of the feasible interval.
        n = 0
        for k, y, u, rad in product((-3, -1, 1, 2), range(-4, 5),
                                    range(-2, 3), (0, Q(1, 3), 1)):
            limits = sorted(truth([Q(y+e, k)], [u]) for e in (-rad, rad))
            r = full([y], [[k]], [u], noise2=rad**2)
            self.assertEqual(2*r.center, sum(limits))
            self.assertEqual(4*r.radius2, (limits[1]-limits[0])**2)
            self.assertLessEqual(r.lower(), limits[0])
            self.assertEqual(r.state == "improved", limits[0] > 0)
            self.assertEqual(r.state == "worse", limits[1] < 0)
            n += 1
        self.assertEqual(n, 540)

    def test_perpendicular_residual_consumes_budget(self):
        # y=(3,4)+(-4,3). Orthogonal mismatch has squared norm 25.
        args = ([-1, 7], [[3], [4]], [1])
        self.assertEqual(full(*args, noise2=24).state, "incompatible")
        r = full(*args, noise2=26)
        self.assertEqual((r.center, r.radius2), (1, Q(4, 25)))
        for h in (Q(4, 5), Q(6, 5)):
            self.assertEqual((-1-3*h)**2+(7-4*h)**2, 26)
            self.assertEqual((truth([h], [1])-r.center)**2, r.radius2)

    def test_first_counterexample_radius(self):
        # Min over h <= 1/2 attained at h=1/2. Do not assume a noise radius.
        args = ([-1, 7], [[3], [4]], [1])
        r = full(*args, noise2=None)
        self.assertEqual((r.state, r.residual2, r.fail2), ("budget_unknown", 25, Q(125, 4)))
        self.assertIsNone(r.lower())
        self.assertEqual(full(*args, noise2=r.fail2).state, "not_certified")
        self.assertEqual(full(*args, noise2=r.fail2-Q(1, 10**50)).state, "improved")
        self.assertEqual(full(*args, noise2=24).state, "incompatible")
        # Perfect data, but the blind component can overturn improvement for free.
        blind = full([1], [[1, 0]], [1, 1], noise2=None)
        self.assertEqual((blind.state, blind.fail2), ("unobservable", 0))

    def test_scalar_threshold_and_tiny_margins(self):
        for shift in (0, Q(1, 10**55), -Q(1, 10**55)):
            y = [Q(3, 4)+shift]
            r = full(y, [[1]], [1], noise2=Q(1, 16))
            s = direction(y, [1], [1], [1], midpoint=Q(1, 2), charge=Q(1, 4),
                          orthogonal2=None, curvature=0, normal2=None)
            self.assertEqual(r.state == "improved", shift > 0)
            self.assertEqual(s.state == "conditional_improvement", shift > 0)
            self.assertEqual(r.lower(), 2*shift)

    def test_perfect_model_anisotropy(self):
        # Same T in two worlds. Keeping the vector permits opposite decisions.
        J, u, d = [[2, 0], [0, 1]], [1, 1], [2, 1]
        for x in ([1, -1], [0, 3]):
            y = [2*x[0], x[1]]
            self.assertEqual(score(y, d), 1)
            self.assertEqual(full(y, J, u, noise2=0).center, truth(x, u))
            self.assertEqual(witness(y, J, u, [Q(1, 2), 1], modes=[], radii=[]),
                             truth(x, u))
            self.assertIsNone(witness(y, J, u, d, modes=[], radii=[]))
        self.assertEqual((truth([1, -1], u), truth([0, 3], u)), (-2, 4))

    def test_cylinder_sharp(self):
        for h in (0, Q(1, 8)):
            # Orthogonal component is (1/2,-1/2) aligned with the leakage.
            x = [1+h, h]
            y = [2*x[0], x[1]]
            args = (y, [2, 1], [1, 1], [4, 1])
            kw = dict(midpoint=Q(5, 2), charge=0, curvature=0, normal2=None)
            self.assertEqual(direction(*args, orthogonal2=None, **kw).state, "missing_bound")
            r = direction(*args, orthogonal2=Q(1, 2), **kw)
            self.assertEqual(r.state == "conditional_improvement", h > 0)
            if h:
                self.assertEqual(r.lower(), truth(x, [1, 1]))

    def test_projection_null_and_quotient(self):
        # A single difference cannot constrain a constant height error.
        J = [[1, -1]]
        self.assertEqual(full([1], J, [2, 1], noise2=0).state, "unobservable")
        c = full([1], J, [2, 1], noise2=0, metric=J)
        self.assertEqual((c.state, c.center), ("improved", 1))
        self.assertEqual(full([1], J, [1, 1], noise2=0, metric=J).state, "unchanged")
        # Model rejection has priority, even with a blind target.
        self.assertEqual(full([1], [[0]], [1], noise2=0).state, "incompatible")

    def test_control_and_shared_modes(self):
        # Target at 4, controls at 0,1. Weights remove intercept and slope.
        J, H = [[1], [0], [0]], [[1, 4], [1, 0], [1, 1]]
        y, w = [3, 2, 2], [1, 3, -4]
        r = full(y, J, [1], nuisance=H, noise2=0)
        self.assertEqual((r.center, r.weight), (1, tuple(w)))
        self.assertEqual(full(y[:2], J[:2], [1], nuisance=H[:2], noise2=0).state,
                         "unobservable")
        modes = [[1, 1, 1], [4, 0, 1], [0, 1, 0], [0, 0, 1]]
        radii = [None, None, Q(1, 10), Q(1, 10)]
        self.assertEqual(box_charge(w, modes, radii), Q(7, 10))
        low = witness(y, J, [1], w, modes=modes, radii=radii)
        self.assertEqual(low, Q(-2, 5))
        # Control errors +.1,-.1. True bias line is 1.9+.2z at ordinate z.
        self.assertEqual(low, truth([3-(Q(19, 10)+4*Q(1, 5))], [1]))
        self.assertIsNone(witness(y, J, [1], [1, 0, 0], modes=modes, radii=radii))
        self.assertEqual(box_charge(w, [[0, 1, 1]], [Q(1, 10)]), Q(1, 10))

    def test_exhaustive_witness_by_two_row_determinants(self):
        # Direct 2x2 inverse, independently of orthogonalization.
        n = 0
        for a, b, c, d in product(range(-2, 3), repeat=4):
            det = a*d-b*c
            if not det:
                continue
            r = full([3, -2], [[a], [c]], [2], nuisance=[[b], [d]], noise2=1)
            x = Q(3*d+2*b, det)
            self.assertEqual(r.weight, (Q(2*d, det), Q(-2*b, det)))
            self.assertEqual(r.center, truth([x], [2]))
            self.assertEqual(r.radius2, Q(16*(d*d+b*b), det*det))
            n += 1
        self.assertEqual(n, 496)

    def test_input_rejection(self):
        for thunk in (lambda: full([1], [[1]], [1], noise2=-1),
                      lambda: full([1], [[1, 1]], [1], noise2=0),
                      lambda: full([1], [[1]], [1], nuisance=[], noise2=0),
                      lambda: score([1], [1, 2]),
                      lambda: score([1], [float("nan")]),
                      lambda: box_charge([1], [[1]], []),
                      lambda: box_charge([1], [[1]], [-1])):
            with self.assertRaises(ValueError):
                thunk()


class Adversaries(unittest.TestCase):
    def test_map_shift_even_after_second_difference(self):
        for s in (Q(1, 10), Q(1, 10**20)):
            def g(x, y):
                return x*y*y

            u = [g(s, j)-g(0, j) for j in (-1, 0, 1)]
            for x in (-1, 0, 1):
                for j in (-1, 0, 1):
                    shifted_map = g(x+s, j)
                    shifted_truth = (x+s)*j**2
                    self.assertEqual(shifted_map, shifted_truth)
            self.assertEqual(truth([0]*3, u), -2*s*s)
            self.assertEqual(truth(u, u), 2*s*s)
            d = [u[0]-2*u[1]+u[2]]
            self.assertEqual(score(d, d), 4*s*s)

    def test_arbitrarily_small_nonlin(self):
        def f(z):
            return Q(z)/(1-z)

        for t in (Q(1, 10), Q(1, 100), Q(1, 10**30)):
            u, x = [t, -t], [2*t, t+t*t]
            D = f(x[0])-f(x[1])
            self.assertEqual(truth(x, u), -2*t**3)
            for a in (t, (f(t)-f(-t))/2):
                y, d = [D/2, -D/2], [a, -a]
                self.assertGreater(score(y, d), 0)
                self.assertLess(score(y, [-a, a]), 0)
            z = [D/(1+D), 0]
            self.assertEqual(f(z[0])-f(z[1]), D)
            self.assertGreater(truth(z, u), 0)
            self.assertGreater(score(list(map(f, x)), list(map(f, u))), 0)

    def test_bounded_base_height(self):
        D, t = Q(45, 356), Q(1, 10)
        for U in (Q(1, 5), Q(1, 8)):
            C = 1-U
            m = D*C*C/(1-D*C)
            self.assertLessEqual(m, U)
            self.assertEqual(U/C-(U-m)/(C+m), D)
            self.assertEqual(m > t, U == Q(1, 8))
        self.assertEqual(D*Q(4, 5)**2/(1-D*Q(4, 5)), Q(9, 100))

    def test_midpoint_guards_and_folds(self):
        # f(z)=z+z^2, step 1, feasible z in [0,1], true x=.6
        args = ([Q(24, 25)], [2], [1], [4])
        kw = dict(midpoint=Q(3, 2), charge=0, orthogonal2=0, normal2=Q(1, 4))
        s = direction(*args, curvature=4, **kw)
        self.assertLess(s.T, 0)
        self.assertEqual(s.lower(), Q(7, 50))
        self.assertLess(s.lower(), truth([Q(3, 5)], [1]))
        self.assertEqual(direction(*args, curvature=9, **kw).state, "slope_not_certified")
        self.assertEqual(direction(*args, curvature=None, **kw).state, "missing_bound")

    def test_common_height_bias_and_independent_anchor(self):
        J = [[1], [2], [0], [3]]
        self.assertEqual(full([1, 2, 0, 3], J, [1], nuisance=J, noise2=0).state,
                         "unobservable")
        r = full([1, 2, 0, 3, 1], J+[[1]], [1], nuisance=J+[[0]], noise2=0)
        self.assertEqual(r.center, 1)
        self.assertEqual(r.weight, (0, 0, 0, 0, 1))

    def test_one_new_row_must_resolve_target_null_component(self):
        # Old system measures x1. Desired x1+x2. A new x2+x3 row
        # responds to x2 but cannot isolate it. A free new offset also fails.
        base = [[1, 0, 0]]
        u = [1, 1, 0]
        self.assertEqual(full([1, 1], base+[[0, 1, 1]], u, noise2=0).state,
                         "unobservable")
        J = base + [[0, 1, 0]]
        self.assertEqual(full([1, 1], J, u, nuisance=[[0], [1]], noise2=0).state,
                         "unobservable")
        self.assertEqual(full([1, 1], J, u, noise2=0).state, "improved")

    def test_catalogue_rebuild(self):
        # Independent targets are rounded catalogue summaries and a separate
        # hand check from the archived signed EN vectors rounded to 7 places.
        data = compute()
        for label, angle, g, gain, T in (
                ("primary", 2.8399225, 1.0637910, 8.612, 0.620794143),
                ("backup", 0.7176125, 1.4541373, 134.061, 0.242495915)):
            z = data[label]
            self.assertAlmostEqual(z["axis_deg"], angle, places=7)
            self.assertAlmostEqual(z["B_m_per_px"], g, places=7)
            self.assertAlmostEqual(z["common_drift_gain"], gain, places=3)
            self.assertAlmostEqual(z["synthetic_common_drift_T_m2"], T, places=6)
            self.assertGreater(score(z["A_EN"], z["B_EN"]), 0)
            self.assertLess(truth([0], [1]), 0)


if __name__ == "__main__":
    unittest.main()
