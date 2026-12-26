"""Small, deterministic counterexamples. No Git inputs or retained observations."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review import (T, amp_control, blend, bounded_split, footprint, np, parts, risk, shapes, trend, win_bound)
from supplement import graph_rank
from evidence import moment_check


class Theory(unittest.TestCase):
    def test_projection_and_closure(self):
        # First window has 3 vertices and a closed triangle; the fit is exact by construction.
        es = np.array([[1, 0], [0, 1], [1, 1], [1, 1], [2, 2], [-3, 1]])
        win = np.array([1, 1, 1, 2, 2, 3])
        w = np.arange(1., 7.)/21
        z = np.array([[1, -1], [4, 2], [5, 1], [1, 3], [0, 6], [1, 1]])
        fit, info = trend(win, es, w, z)
        np.testing.assert_allclose(fit[:3], z[:3])
        self.assertEqual(info["rank_lt2"], 2)
        self.assertEqual(info["no_df"], 1)
        self.assertEqual(graph_rank(["ab", "bc", "ac"]), 2)
        self.assertEqual(graph_rank(["ab", "ac", "de", "cd", "bc"]), 4)
        np.testing.assert_allclose((w*(z**2).T).sum(1), (w*(fit**2+(z-fit)**2).T).sum(1))
        np.testing.assert_allclose(fit[3], [1./6., 3.])

    def test_empty_band(self):
        out = []
        z = np.ones((2, 10))
        shapes(out, "test", "point", np.array([.6, .4]), z, z, np.array([20., 50.]))
        self.assertTrue(all(x["edges"] == 0 and x["rms_m"] is None for x in out if x["band"] == "gt50"))

    def test_risk_and_delete_orbit(self):
        tr = np.array([0, 0, 1, 2, 2])
        ids = np.unique(tr)
        w = np.array([.02, .23, .15, .08, .25])
        t = np.array([-1., 2., -1., 0., -4.])
        j = np.array([1., 2., 4., 1., -2.])
        y = np.array([.25, -.5, 2.5, 7., -3.])
        d = j-t
        scores = np.zeros((len(ids), 10))
        for k in ids:
            a = tr == k
            scores[k, 0], scores[k, T] = [w[a] @ (method[a]-y[a])**2 for method in (j, t)]
        u, v = np.where(tr == 0, d, 0.), np.where(tr == 0, 0., d)
        q = w/w.sum()
        r = risk(q, w, tr, ids, d, u, v, scores, 0)
        g = lambda delta: (t+delta-y)**2-(t-y)**2
        self.assertAlmostEqual(r["slope"], 2*(q @ ((t-y)*d)))
        for key, alpha in [("q25", .25), ("q50", .5), ("q75", .75)]:
            a = g(alpha*d)
            self.assertAlmostEqual(r[key], q @ a)
            dropped = [np.average(a[tr != k], weights=w[tr != k]) for k in ids]
            self.assertAlmostEqual(r[key+"_drop_min"], min(dropped))
            self.assertAlmostEqual(r[key+"_drop_max"], max(dropped))
        for name, direction in [("trend", u), ("remainder", v)]:
            self.assertLessEqual(r[name+"_only_lo"], q @ g(direction))
            self.assertGreaterEqual(r[name+"_only_hi"], q @ g(direction))
        self.assertEqual(parts(1, 0, 0, 0), (0, 0, 0, 0))
        with self.assertRaises(ValueError):
            parts(1, 4, .5, 0)
        self.assertAlmostEqual(blend(r["delta_m2"], q @ (d*d), -1.), q @ g(-d))

    def test_lipschitz_and_knapsack(self):
        w = np.array([.2, .5, .3])
        cap = np.array([.3, .1, 2.])
        self.assertAlmostEqual(win_bound(w, cap, -.63), .4, places=7)
        self.assertEqual(win_bound(w, cap, 0.), 0.)
        with self.assertRaises(ValueError):
            win_bound(w, cap, 1.)
        for c in (1, 5, 20):
            for e in (-7., -.1, 2., 12.):
                loss = lambda a: min(abs(e+a), c)
                for u in (-4., .5, 8.):
                    for v in (-2., 0., 7.):
                        g = loss(u+v)-loss(0.)
                        self.assertLessEqual(abs(g), min(abs(u+v), c)+1e-12)
                        lo, hi = bounded_split(g, min(c, abs(u)), min(c, abs(v)))
                        self.assertTrue(lo-1e-12 <= loss(u)-loss(0) <= hi+1e-12)

    def test_nested_masks(self):
        w, y = np.array([.25, .1, .65]), np.array([.25, .5, 1.25])

        def record(j, t, n):
            z = np.zeros((3, 10))
            z[:, 0], z[:, T] = j, t
            ok = np.arange(3) < n
            fee = w[ok] @ np.minimum(1., abs(z[ok]-y[ok, None]))
            z[~ok] = np.nan
            return NS(v=z, ok=ok, p=w[ok].sum(), sums={"cap1": fee[None, :]})

        disc = record([0, .5, 0], [.5, .2, 0], 2)
        for n in (2, 3):
            pt = record([.2, .2, -1], [1, .5, 0], n)
            f = footprint(NS(w=w, modes=dict(disc=disc, point=pt)), 0, 1)
            common_point = .25*(.05-.75)+.1*(.30-0.)
            self.assertTrue(f["common_point_lo_m"]-1e-12 <= common_point <= f["common_point_hi_m"]+1e-12)
            if n == 2:
                self.assertAlmostEqual(f["effect_lo_m"], f["effect_hi_m"])

    def test_amplitude(self):
        q = np.array([.1, .2, .7])
        p, j, t, y = np.array([[0., -1., 2.], [3., 2., 2.], [4., 3., 1.], [2., 1., 0.]])
        risk_of = lambda z: q @ (z-y)**2
        a = amp_control(q, j, t, p, risk_of(j), risk_of(t), risk_of(p))
        b = p+a["scale"]*(j-p)
        self.assertAlmostEqual(q @ ((b-t)*(j-p)), 0.)
        self.assertAlmostEqual(a["scaled_minus_t_m2"], risk_of(b)-risk_of(t))
        self.assertAlmostEqual(a["j_minus_scaled_m2"], risk_of(j)-risk_of(b))

    def test_equal_disk_opposite_center(self):
        # s=r^2/R^2 is uniform in area. Midpoint quadrature is exact on these affine functions of s.
        s = (np.arange(128)+.5)/128
        t, j = np.zeros_like(s), 1-1.5*s
        flat, bump = np.zeros_like(s), 1-2*s
        for world in (flat, bump):
            self.assertAlmostEqual(world.mean(), 0.)
            self.assertAlmostEqual(abs(j.mean()-world.mean())-abs(t.mean()-world.mean()), .25)
        self.assertLess(abs(0.-0.), abs(1.-0.))
        self.assertGreater(abs(0.-1.), abs(1.-1.))

    def test_metric_reversal(self):
        j, t = np.array([0., 0., 5.]), np.array([.75, .75, 0.])
        self.assertLess(np.minimum(j, 1.).sum(), np.minimum(t, 1.).sum())
        self.assertGreater(np.minimum(j, 5.).sum(), np.minimum(t, 5.).sum())
        self.assertGreater((j*j).sum(), (t*t).sum())

    def test_support_fail_closed(self):
        row = dict(original=3, predicted=2, available=2, original_mass=.5, prediction_mass=.3,
                   available_mass=.3, coverage=.6, mae_m=.2, rmse_m=.3)
        for c in (1, 5, 20):
            row.update({"observed"+str(c): .12, "service"+str(c): .12+.4*c})
        moment_check(row, 2, 3, 2, .3)
        for field in ("predicted", "available", "available_mass", "coverage", "service5", "rmse_m"):
            with self.assertRaises(ValueError):
                moment_check(dict(row, **{field: 0.}), 2, 3, 2, .3)


if __name__ == "__main__":
    unittest.main()
