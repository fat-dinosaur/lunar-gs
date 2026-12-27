"""Deterministic fixtures only. Run with python -I -B -X utf8 through py312."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import sys
from pathlib import Path
import unittest
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / f) for f in ("04_月球数据", "05_算法代码")]
import numpy as np
import morph_linear as old
from guarded_detail.operators import E, S, SIZE, N, remove, factor, stress
from midpoint_innovation import ball, soft, predict, _evaluate, METHODS

close = np.testing.assert_allclose
X = np.sin(.25*E+.4*S) + np.cos(.1*E*S) + .005*E*S


class ProofTests(unittest.TestCase):
    def test_density_and_chord(self):
        """Compare log densities point by point, including determinant signs."""
        mu, y = np.array([1., -.3, 0.]), np.array([.7, -.8, .5])
        w = np.array([[2., 1., 0.], [1., 1., 0.], [0., 0., 0.]])
        p = np.array([[.6, -.1, .2], [.7, .1, .6], [.3, .2, .4]])
        s = .08
        i = np.eye(3)
        cov = (np.diag([1., 1.2, .3]), i+.2*np.ones((3, 3)))
        u = y-p@y/2
        def ldet(a):
            sign, ld = np.linalg.slogdet(a)
            self.assertEqual(sign, 1.)
            return ld
        lower = []
        for v in cov:
            t = s*v@w@p
            z = .5*(t+t.T)
            self.assertLess(np.linalg.norm(z, 2), ball.RHO)
            c = (-np.log1p(-ball.RHO)-ball.RHO)/ball.RHO**2
            lower.append(np.trace(z)-c*np.sum(z*z))
        for f in np.linspace(0., 1., 51):
            v = (1.-f)*cov[0]+f*cov[1]
            d = np.linalg.inv(v)
            m = d+2*s*w
            n = d+s*w@p
            r = n@y-m@mu
            h = u@w@np.linalg.solve(i+2*s*v@w, u)-.25*(p@y)@w@(p@y)
            k = mu@w@(mu-p@y)
            ld = ldet(i+s*v@w@p)
            self.assertGreaterEqual(ld, (1.-f)*lower[0]+f*lower[1])
            left = -.5*(y-mu)@d@(y-mu)+.5*ldet(d)
            left += s*(h-k)+ld-.5*ldet(i+2*s*v@w)
            right = -.5*r@np.linalg.solve(m, r)+ldet(n)-.5*ldet(m)
            close(left, right, atol=5.e-15, rtol=0.)

    def test_adaptive_freeze_false(self):
        # mu=0. P_y projects orthogonally off y. The bogus L is >0 even at norm zero.
        n, s = 256, .5
        ld = (n-1)*np.log1p(s)-n/2*np.log1p(2*s)
        self.assertGreater((ld-np.log(4/.0099))/s, 0.)

    def test_reference_and_tensors(self):
        a = ball.reference(X)
        close(ball.reference(.5+S-.2*E), .5+S-.2*E, atol=5.e-14)
        for i, j in ((0, 0), (1, 22), (32, 32), (64, 62)):
            ok = (abs(S-S[i,j]) <= 4.5) & (abs(E-E[i,j]) <= 4.5)
            mat = np.stack([np.ones(ok.sum()), (S-S[i,j])[ok], (E-E[i,j])[ok]]).T
            close(a[i,j], np.linalg.lstsq(mat, X[ok], rcond=None)[0][0], atol=1.e-12)
        s, _, tab = ball.fixed()
        for e, op in enumerate((factor, stress)):
            l, r = ball.terms(e)
            y = sum(h @ X @ v.T for h, v in zip(l, r, strict=True))
            raw = op(op(old.gram(a)))
            adj = old.gram(op(op(X)))
            adj = ((ball.M+ball.D).T @ adj @ ball.M + ball.M.T @ adj @ ball.D)
            close(y, (raw+adj)/2, atol=1.e-16)
            self.assertLess(s*tab[e][2], ball.RHO)

    def test_ray_distance(self):
        # Compare against a direct nonnegative ray sweep in Euclidean coordinates.
        a, p = np.array([1., -.5]), np.array([[.5, .75], [0., 0.], [1., -.5]])
        w = np.array([[.4, .3], [-1., .7], [0., 0.]])
        h = p-a
        x = np.array([2., 3.])
        ell = w@x - np.array([.2, .1, .1])
        r2 = np.linalg.norm(x-a/2)**2
        z = np.linspace(0., 100., 10001)[None, :, None]
        v, j, t = ball.optimize(r2, (p*p).sum(1), (h*h).sum(1), p@w.T,
                                h@w.T, w@a, (w*w).sum(1), ell)
        self.assertTrue((v <= x@x-p@x).all())
        for i, q in enumerate(p):
            u = q + z*w[:, None, :]
            vals = (ell[:, None]*z[..., 0] - .25*(u*u).sum(-1)
                    + np.maximum(0., np.sqrt(r2)-.5*np.linalg.norm(u-a, axis=-1))**2)
            self.assertGreaterEqual(v[i]+2.e-10, vals.max())
            self.assertGreaterEqual(t[i], 0.)
            self.assertTrue(0 <= j[i] < len(w))

    def test_piecewise_bound(self):
        """Full-grid subblocks, secants, determinant and perspective at interior t."""
        m, beta, sd = soft.table()
        ids = np.arange(0, len(sd), 77)
        phi = soft.dct(np.eye(N), axis=0, norm="ortho")
        v = phi[soft.I[ids], :, None]*phi[soft.J[ids], None, :]
        q = old.triple(v)
        raw = np.array([op(v).reshape(len(v), -1) @ op(q).reshape(3, len(v), -1)
                        .transpose(0, 2, 1) for op in (factor, stress)])
        close(m[:, :, ids][:, :, :, ids], .5*(raw+raw.swapaxes(-1,-2)), atol=1.e-16)
        for k in range(3):
            pen = []
            for e in (0, 1):
                a = raw[e, k]
                b = beta[e,k,0]
                pen.append(-b*np.linalg.slogdet(np.eye(len(v))-(a+a.T)/(2*b))[1])
            for t in np.linspace(0., 1., 31):
                mat = (1-t)*raw[0,k]+t*raw[1,k]
                b = (1-t)*beta[0,k,0]+t*beta[1,k,0]
                self.assertLess(np.linalg.eigvalsh(.5*(mat+mat.T))[-1], b)
                sign, logdet = np.linalg.slogdet(np.eye(len(v))-mat/b)
                self.assertEqual(sign, 1.)
                self.assertLessEqual(-b*logdet, (1-t)*pen[0]+t*pen[1]+1.e-16)
        z = np.array([-3., -1., .5, 1., 2.])
        val = np.sign(z)*np.maximum(0., abs(z)-1.)
        diff = np.diff(val)/np.diff(z)
        self.assertTrue(((0. <= diff)&(diff <= 1.)).all())
        self.assertEqual(np.count_nonzero(val), 2)

    def test_interface(self):
        for y in (np.zeros(SIZE), .4+E+.05*S, X):
            out = _evaluate(y, METHODS)
            maps, info = old.predict(y)
            close(out["original"][0]["update"], maps["update"], rtol=0., atol=0.)
            self.assertEqual(out["original"][1]["why"], info["why"])
            for name, (maps, info) in out.items():
                if y is not X:
                    self.assertFalse(info["moved"])
                if not info["moved"]:
                    close(maps["plane"], maps["update"], atol=0., rtol=0.)
                if name.endswith("moving"):
                    z = out[name.replace("moving", "origin")][0]["queries"]
                    close(maps["queries"], z, atol=0., rtol=0.)
        for invalid in (X.astype("f4"), X[:-1], np.full_like(X, np.nan)):
            with self.assertRaises(ValueError):
                predict(invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
