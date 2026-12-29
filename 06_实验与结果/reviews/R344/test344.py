"""CPU 人工反例和逐项求和。无需实拍输入。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render344 as r


class Readout(unittest.TestCase):
    def test_projection(self):
        xyz = np.array([[0., 0., 2.], [.1, .03, 4.]])
        q = np.array([[2**-.5, 0., 2**-.5, 0.], [1., 0., 0., 0.]])
        cov = r.covariance(q, np.array([[1., 2., 3.], [1., 2., 3.]]))
        np.testing.assert_allclose(cov[0], np.diag([9, 4, 1]), atol=1.e-14)
        l, right = (r.project(xyz, cov, eye) for eye in (False, True))
        np.testing.assert_equal(l["uv"][0], r.PP)
        np.testing.assert_allclose(l["uv"][:, 0]-right["uv"][:, 0], r.F*r.B/xyz[:, 2])
        np.testing.assert_allclose(l["v"][0], 1.)
        # 无正则时的射线条件方差也等于 1/(d' Σ^-1 d)，d_z=1。
        for eye, pr in ((0., l), (r.B, right)):
            d = (xyz-[eye, 0., 0.])/xyz[:, 2:]
            precision = np.einsum("ij,ijk,ik->i", d, np.linalg.inv(cov), d)
            np.testing.assert_allclose(pr["v"], 1./precision)

    def test_slope_and_swap(self):
        s = np.eye(2)[None]
        g0, g03, v = r.conditional(s, np.array([[.09, 0.]]), np.array([.01]))
        m = np.array([[2.+g0[0, 0]], [2.08]])
        self.assertGreater(m[0, 0], 2.08)
        self.assertLess(2.+g03[0, 0], 2.08)
        np.testing.assert_allclose(v, .0019)
        a = r.screen_alpha(np.repeat(s/1.3, 2, axis=0), np.array([[1.], [0.]]),
                           np.zeros((2, 1)), np.array([.5*np.exp(1/2.6), .5]))
        gray = np.array([.8, .2])
        wt, alpha = r.composite(a)
        np.testing.assert_allclose([alpha[0], (wt*m).sum()/alpha[0], (wt[:, 0]@gray)],
                                   [.75, (2*2.09+2.08)/3, .45])
        z, c, image, _ = r.reordered(a, m, gray)
        np.testing.assert_allclose([c[0], z[0], image[0]], [.75, (2*2.08+2.09)/3, .30])

    def test_early_stop(self):
        # 触发早停的核也不合成。先看更近的局部深度反而可使平均深度变大。
        a = np.array([[.99], [.5], [.985]])
        gray = np.array([.4, .8, .2])
        m = np.array([[1.98], [2.09], [2.08]])
        wt, alpha = r.composite(a)
        z, c, image, n = r.reordered(a, m, gray)
        self.assertEqual(n[0], 2)
        np.testing.assert_allclose([alpha[0], c[0], image[0]], [.995, .99985, .39797])
        self.assertGreater(z[0], (wt*m).sum()/alpha[0])
        np.testing.assert_allclose(z[0], (.99*1.98+.00985*2.08)/.99985)
        # 两个前缀核使换序后少保留一个核。
        a = np.array([[.98], [.98], [.5], [.985]])
        m = np.array([[1.96], [1.98], [2.09], [2.08]])
        _, alpha = r.composite(a)
        _, c, _, n = r.reordered(a, m, np.ones(4))
        np.testing.assert_allclose([alpha[0], c[0], n[0]], [.9998, .9996, 2.])

    def test_cutoff_tie_and_empty(self):
        a = r.screen_alpha(np.repeat(np.eye(2)[None], 3, axis=0), np.zeros((3, 1)),
                           np.zeros((3, 1)), np.array([1., 1/255., 1/256.]))
        np.testing.assert_equal(a[:, 0], [.99, 1/255., 0.])
        a = np.array([[.5, 0.], [.5, 0.]])
        z, c, image, _ = r.reordered(a, np.ones((2, 2)), np.array([1., 0.]))
        np.testing.assert_equal([z, c, image], [[1., 0.], [.75, 0.], [.5, 0.]])

    def test_vector_vs_scalar(self):
        rng = np.random.default_rng(344)
        a = rng.uniform(.05, .95, size=(24, 51))
        a[rng.random(a.shape) < .25] = 0.
        m = rng.uniform(.1, 5., size=a.shape)
        g = rng.random(len(a))
        measured = np.stack(r.reordered(a, m, g))
        for j in range(a.shape[1]):
            t, z, image, count = 1., 0., 0., 0
            for i in sorted(range(len(a)), key=lambda k: m[k, j]):
                if a[i, j] == 0.:
                    continue
                if t*(1.-a[i, j]) < .0001:
                    break
                z += t*a[i, j]*m[i, j]
                image += t*a[i, j]*g[i]
                t *= 1.-a[i, j]
                count += 1
            np.testing.assert_allclose(measured[:, j], [z/(1.-t), 1.-t, image, count],
                                       rtol=1.e-13, atol=1.e-14)


if __name__ == "__main__":
    unittest.main()
