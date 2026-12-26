"""R108 deterministic analytic fixtures and fault injections. Only development data."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import audit as a
import numpy as np


class Operators(unittest.TestCase):
    def test_projection_and_features(self):
        rng = np.random.default_rng(108)
        u, v = rng.normal(size=(2, 65, 65))
        self.assertLess(abs(a.project(9.+a._r-3*a._c)).max(), 1e-11)
        p = a.project(u)
        self.assertLess(abs(a.project(p)-p).max(), 3e-14)
        means = np.lib.stride_tricks.sliding_window_view(p, (3, 3)).mean(axis=(-2, -1))
        chord = np.r_[(means[4:]-means[:-4]).ravel(), (means[:, 4:]-means[:, :-4]).ravel()]
        self.assertEqual(chord.size, 7434)
        self.assertLess(abs(a.features(u)[1]-chord).max(), 2e-15)
        for j, (x, y) in enumerate(zip(a.features(u), a.features(v))):
            self.assertAlmostEqual((x@y)/x.size, np.sum(v*a.dual(u)[j]), places=14)
            self.assertAlmostEqual((x@x)/x.size, a.losses(u)[j], places=14)
        self.assertLess(abs(a.plane(1.+.1*a._r+.2*a._c)-(1.+.1*a._r+.2*a._c)).max(), 1e-12)

    def test_factor_axes_and_variance(self):
        q = np.zeros((65, 65))
        q[0, 0] = 1.
        h0, h1 = a.nominal(q), a.pressure(q)
        self.assertAlmostEqual(np.linalg.norm(h0), .65)
        self.assertAlmostEqual(np.linalg.norm(h1), .975)
        self.assertEqual(h0[0, -2], h0[-2, 0])
        self.assertGreater(h1[0, -4], 0.)
        self.assertEqual(h1[-4, 0], 0.)
        self.assertLess(abs(a.nominal(a.corrected(q))-a.pressure(h1)).max(), 1e-14)
        power = ((h0@a._R.T)**2).sum(axis=0)
        for t in (0., .17, .5, .94, 1.):
            expected = (1-t)*np.sum(h0*h0)+t*np.sum(h1*h1)
            expected += np.sum(((1-t)*h0+t*a.corrected(q))**2)
            self.assertAlmostEqual(expected, a._variances(power, [t])[0], places=13)

    def test_real_frequency_window(self):
        # Set a single cosine pair in each wedge. Their cutoffs are analytic.
        def mode(row, col, df, t):
            j, k = 2*row-1, 2*col-1
            energy = (df-2*np.sqrt(7*df))*(1+t*(a._ratio[k]-1))
            v = np.outer(a._R[j], a._R[k])*a._a0*a._eig[j]*a._eig[k]
            return np.sqrt(energy)*v
        lo = mode(20, 10, 520, .73)
        hi = mode(1, 21, 1536, .22)
        self.assertEqual(a.calibration(lo+hi), (28/128, 94/128))
        self.assertEqual(a.calibration(lo+hi+2+.06*a._c), (28/128, 94/128))
        self.assertEqual(a.calibration(lo), (0., 1.))
        self.assertEqual(a.calibration(lo+mode(1, 21, 1536, .9)), (0., 1.))
        self.assertEqual(a.calibration(np.zeros_like(lo)), (0., 1.))

    def test_finite_corner_envelope(self):
        # Make the exact endpoint values vanish. The true interior can be negative.
        p = np.zeros((2, 2, 10, 65))
        p[..., -1] = 1.
        s = a.Z*np.sqrt(a._variances(p, [0., 1.]))
        t = np.linspace(0., 1., 1025)
        val = (s[0]+t[:, None, None, None]*(s[1]-s[0])-a.Z*np.sqrt(a._variances(p, t)))
        self.assertLess(val.min(), -.1)
        bounds = a.corners(s, p, (0., 1.)).min(axis=(0, 1))
        self.assertTrue((bounds <= val.mean(axis=2).min(axis=0)+1.e-14).all())

    def test_tent_moments(self):
        t = np.arange(-64., 65.)
        for scale in a.SIGMA:
            g = np.exp(-.5*(t/scale)**2)
            w = np.maximum(0, a.tent_radius(scale)-abs(t))
            self.assertAlmostEqual((g@t**2)/sum(g), (w@t**2)/sum(w), places=12)
            ga, te = (a.kernel(scale, k) for k in ("gauss", "tent"))
            self.assertGreater(abs(ga-te).max(), .001)
            self.assertTrue(np.any(te[0] < 0))

    def test_optimum_points(self):
        d = np.zeros((5, 65, 65))
        d[0] = (a._r/32)**2
        f, g = a.losses(d[0])
        # Force a crossing at 0.6 with opposite one-sided derivatives.
        self.assertGreater(f, g)
        scores = -np.ones((2, 5))
        scores[:, 0] = .6*np.array([3*f+g, f+3*g])/4
        w, value, _, kind = a.optimum(d, scores)
        self.assertEqual(kind, "cross")
        self.assertAlmostEqual(w[0], .6, places=13)
        self.assertGreater(value, a.CUT)
        for j in range(2):
            scores[:, 0] = 1.
            scores[j, 0] = (f, g)[j]*.37
            w, _, _, kind = a.optimum(d, scores)
            self.assertAlmostEqual(w[0], .37, places=13)
            self.assertEqual(kind, ("height", "chord")[j])
        # Scalar cutoff fixture, no claim that these scores come from a scene.
        d[:] = 0.
        for x, expected in ((a.CUT, 1.), (np.nextafter(a.CUT, 0.), 0.)):
            scores[:, 0] = x/2
            self.assertEqual(a.optimum(d, scores)[0][0], expected)

    def test_zero_and_unobservable_noise(self):
        # With a constant observation and opposite training copies the paired
        # directions cancel. A scale change of whitened zeta need not change a receipt.
        y = np.zeros((65, 65))
        maps = {m: y.copy() for m in a.FIXED+a.UPDATED}
        notes = {m: dict(weights=[0.]*5, lb=[0., 0.]) for m in a.UPDATED}
        self.assertTrue(a.verify(y, y, maps, notes))
        self.assertTrue(a.verify(y, np.ones_like(y), maps, notes))


class Injection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These two dependencies generate the test subject only.
        sys.path[:0] = [str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
        from guarded_detail import predict
        from relief_fission import generate
        scene = generate(bytes(range(32)), 0)[0]
        cls.y, cls.z = scene["y"], scene["zeta"]
        cls.output, cls.notes = predict(cls.y, cls.z)
        a.verify(cls.y, cls.z, cls.output, cls.notes)

    def reject(self, maps, notes):
        with self.assertRaises(ValueError):
            a.verify(self.y, self.z, maps, notes)

    def test_each_map(self):
        for name in self.output:
            out = self.output.copy()
            out[name] = out[name].copy()
            out[name][0, -1] += 1e-6
            self.reject(out, self.notes)

    def test_each_note(self):
        for name in self.notes:
            for key in ("weights", "lb"):
                notes = deepcopy(self.notes)
                notes[name][key][0] += 1e-5
                self.reject(self.output, notes)

    def test_bad_keys_arrays_and_nonfinite(self):
        maps = self.output.copy()
        del maps["control"]
        self.reject(maps, self.notes)
        self.reject(self.output, dict(self.notes, fake={}))
        for bad in (self.y[1:], self.y.astype("<f4"), self.y*np.nan):
            with self.assertRaises(ValueError):
                a.verify(bad, self.z, self.output, self.notes)
        for bad in (True, float("nan"), float("inf"), -1.):
            notes = deepcopy(self.notes)
            notes["control"]["weights"][2] = bad
            self.reject(self.output, notes)
        with self.assertRaises(ValueError):
            a.verify(self.y, -self.z, self.output, self.notes)

    def test_tent_swapped_for_gaussian(self):
        notes = dict(self.notes, control=self.notes["calibrated"])
        self.reject(dict(self.output, control=self.output["calibrated"]), notes)

    def test_coherent_but_inferior(self):
        # Recompute the map AND both gains for a legal but inferior half-step.
        b = a.plane(self.y)
        d = a.directions(self.y, b, ("gauss",))
        scores = np.einsum("mkij,ij->mk", a.dual(d), self.y-b)
        w = np.asarray(self.notes["reuse"]["weights"])/2
        move = np.einsum("i,ijk->jk", w, d)
        lb = 2*scores@w-a.losses(move)
        self.assertGreater(min(lb), a.CUT)
        notes = dict(self.notes, reuse=dict(weights=w.tolist(), lb=lb.tolist()))
        self.reject(dict(self.output, reuse=b+move), notes)
        stop = dict(weights=[0.]*5, lb=[0.]*2)
        self.reject(dict(self.output, guard=self.output["plane"]), dict(self.notes, guard=stop))


if __name__ == "__main__":
    unittest.main(verbosity=2)
