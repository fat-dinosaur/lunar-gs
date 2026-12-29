"""Small synthetic and algebra checks. No images or project caches."""
from math import erf, pi, sqrt
from statistics import NormalDist
import unittest

from audit326 import masks, record, select, triples
from counter326 import independent_bins, normal_bins
from verify326 import metrics, combine
import numpy as np


class Cases(unittest.TestCase):
    def test_strips(self):
        k, y, x = np.indices((2, 19, 14))
        q = (k+1)*x*x*.001+y*.02
        ok = np.ones(q.shape, bool)
        ok[0, 8, 0] = False
        k, y, x = [a.ravel() for a in (k, y, x)]
        for h in (0, 8, -8):
            c = triples(q, ok, k, y, x, h)
            for i, (j, r, s) in enumerate(zip(k, y, x, strict=True)):
                valid = 0 <= r+h < 19 and 4 <= s < 10 and ok[j, r+h, [s-4, s, s+4]].all()
                if valid:
                    self.assertAlmostEqual(c[i], 32*(j+1))
                else:
                    self.assertTrue(np.isnan(c[i]))

    def test_labels_and_gaps(self):
        z = np.array([0., 1., 1., 1., 4., np.nan, np.nan])
        use = np.isfinite(z)
        label, q = select(z, use, None)
        np.testing.assert_array_equal(label, [1, 1, 1, 1, 4, 0, 0])
        np.testing.assert_equal(q, [1., 1., 1.])
        p = np.arange(7.)
        p[1] = np.nan
        flags = masks(dict(c=z, proxy=p, outside=np.arange(7) == 6))
        np.testing.assert_array_equal(flags["outside"] | flags["noQ"], flags["missing"])
        self.assertEqual(int(flags["common"].sum()), 4)
        self.assertEqual(int(flags["removed"].sum()), 1)
        self.assertEqual(int(flags["noQ"].sum()), 1)
        self.assertEqual(combine([{"n":0}, {"n":2}], True), {"n":0})

    def test_update_and_common_noise(self):
        rng = np.random.default_rng(326)
        n, c = rng.normal(size=(2, 60))
        a, b = rng.normal(size=(2, 60, 2))
        u = b-a
        def pack(q):
            data = dict(raw=a-q[:, None], pc=b-q[:, None], c=c, proxy=abs(c))
            row = record("A", "main", "station", 1, data, np.ones(60, bool))
            metrics(row)
            return row
        truth, observed = pack(n*0), pack(n)
        self.assertAlmostEqual(truth["d_D"], observed["d_D"])
        for field in ("d_T", "d_K"):
            diff = observed[field]-truth[field]
            self.assertAlmostEqual(diff, -(n*u.sum(axis=1)).mean())
            self.assertLessEqual(abs(diff), np.sqrt((n*n).mean())*observed["rms_sum"])
        # Check the bound on isolated edges without endpoint constraints.
        exact = pack(-u.sum(axis=1))
        self.assertAlmostEqual(exact["d_K"]-truth["d_K"], exact["rms_sum"]**2)
        secant = pack(n-.5*c)
        self.assertAlmostEqual(observed["rest_T"], secant["d_T"])
        self.assertAlmostEqual(observed["rest_K"], secant["d_K"])

    def test_delta_not_noise_energy(self):
        raw = np.array([[3., 3.], [-3., -3.]])
        pc = -raw
        d = dict(raw=raw, pc=pc, c=np.ones(2), proxy=np.ones(2))
        row = record("B", "main", "pooled", 2, d, np.ones(2, bool))
        metrics(row)
        self.assertEqual(row["d_T"], 0)
        self.assertEqual(row["u_T"], 36)
        self.assertNotIn("ratio", row)
        self.assertEqual(row["joint75"], "no_increase")
        d["pc"] = raw + np.array([1., -1.])
        row = record("B", "main", "pooled", 2, d, np.ones(2, bool))
        metrics(row)
        self.assertEqual(row["u_sum2"], 0)
        self.assertEqual(row["ratio"], 2)
        self.assertNotIn("min_T", row)

    def test_stationary_formula(self):
        # Independent quadrature of both conditional moments.
        nodes, weights = np.polynomial.legendre.leggauss(48)
        z, left = NormalDist(), 0.
        for k, p, mae, mse in normal_bins():
            right = z.inv_cdf(.5+k/8) if k < 4 else 10.
            x = (left+right)*.5+(right-left)*nodes*.5
            w = weights*(right-left)*np.exp(-.5*x*x)/sqrt(2*pi)/p
            mu = sqrt(1.5)*x
            fold = np.exp(-mu*mu)/sqrt(pi)+mu*np.array([erf(m) for m in mu])
            self.assertAlmostEqual(mae, float((w*fold).sum()), places=10)
            self.assertAlmostEqual(mse, float((w*(.5+mu*mu)).sum()), places=10)
            left = right

    def test_perfect_recovery(self):
        rows = list(independent_bins())
        self.assertEqual(rows[0], (1, 2.5, 1.5, -4.))
        self.assertEqual(rows[3], (4, 1., 1.5, 2.))
        self.assertEqual(sum(r[3] for r in rows)/4, -1.)

    def test_stripe_alias(self):
        # One draw of a stationary column disturbance repeated down a strip.
        q = np.broadcast_to(np.random.default_rng(326).normal(size=21), (1, 64, 21))
        k, y, x = np.nonzero(np.ones_like(q))
        use = (x >= 4) & (x < 17) & (y >= 8) & (y < 56)
        def c(h):
            return abs(triples(q, np.isfinite(q), k[use], y[use], x[use], h))
        np.testing.assert_equal(c(0), .5*(c(-8)+c(8)))


if __name__ == "__main__":
    unittest.main()
