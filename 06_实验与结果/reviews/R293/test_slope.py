"""Synthetic checks independent of observations and survey data files."""
import unittest
import numpy as np
from geometry import local, ambiguity, ideal, plane_z, chords, tangent
from fit import axis, models, residual, scores


class Checks(unittest.TestCase):
    def test_planes(self):
        x, y = np.array([930., 1270.]), np.array([400., 900.])
        k = np.array([[2000., 0., 950.], [0., 2100., 610.], [0., 0., 1.]])
        for p, q in ((0., 0.), (.3, -.1), (-.13, .14)):
            for h in (2, 8):
                z = [plane_z(x+u, y+v, p, q, k) for u, v in [(-h, 0), (h, 0), (0, -h), (0, h)]]
                r, f = chords(x, y, z, k, h*2)
                pq, front, valid = tangent(r, f)
                np.testing.assert_allclose(pq, [[p, q]]*2, atol=2.e-13)
                self.assertTrue(front.all() and valid.all())
                self.assertFalse(tangent(r, -f)[1].any())

    def test_local(self):
        for site in "ABC":
            t, g = local(site)
            step = 1.e-6*np.eye(2)
            np.testing.assert_allclose((ideal(t, step)-ideal(t, -step))/2.e-6, g, atol=1.e-8)
            for yaw in (-10., 0., 10.):
                d = local(site, yaw=yaw)[1]
                self.assertTrue(d[0] < 0 and (d[1] > 0) == (site != "C"))
        t, u, v = ambiguity()
        np.testing.assert_allclose(ideal(t, u), ideal(t, v), atol=1.e-14)
        np.testing.assert_allclose(u[:, 0], -v[:, 0])

    def test_reversal(self):
        t, g = local("B")
        s = np.array([[-.02, -.01], [0., .02]])
        self.assertGreater(np.diff(s@g).item(), 0.)
        self.assertLess(np.diff(ideal(t, s)).item(), 0.)

    def test_ols(self):
        rng = np.random.default_rng(293)
        a = rng.normal(size=(2000, 11))
        a[:, 0] = 1.
        a[:, 3:5] += 5.
        a[:, 6] += 2.*a[:, 3]-1.7*a[:, 4]
        tr, te = a[:1500], a[1500:]
        for group in ("main", "jitter", "lag"):
            for spec in models(group):
                _, model, i, j = spec
                def design(x, idx):
                    cols = [x[:, 0]]
                    if model.startswith("xy"):
                        cols.extend(x[:, 1:3].T)
                    if model in ("xyr", "ratio"):
                        cols.append(x[:, 3]-x[:, idx])
                    if model in ("xy30", "i30", "pair", "xypair"):
                        cols.append(x[:, 3])
                    if model in ("xy270", "i270", "pair", "xypair"):
                        cols.append(x[:, idx])
                    return np.column_stack(cols)
                b = np.linalg.lstsq(design(tr, i), tr[:, 5:7], rcond=None)[0]
                e = te[:, 5:7]-design(te, j)@b
                err, _ = residual(tr.T@tr, te.T@te, spec, axis("A"))
                np.testing.assert_allclose(err, np.sum((e@axis("A"))**2, axis=0), atol=1.e-8)

    def test_rejection(self):
        a = np.ones((1255, 7))
        parts = [a[:1000], a[1000:]] + [a[:0]]*4
        out = {"bands":[], "folds":[], "scores":[]}
        scores(out, dict(site="B", span=4, group="main"), [v.T@v for v in parts])
        self.assertTrue(all(r["status"] == "small" for r in out["folds"]))
        self.assertIsNone(residual(a.T@a, a.T@a, ("ratio", "ratio", 4, 4), axis("B"))[0])


if __name__ == "__main__":
    unittest.main()
