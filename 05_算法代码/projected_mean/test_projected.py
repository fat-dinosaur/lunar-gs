"""小型独立恒等式检查，CPU 单线程。"""

from itertools import product
import unittest

import numpy as np

from projected import geometry, predict
from scene import E, F, H, R, S, Scene, material


class ProjectionTests(unittest.TestCase):
    def test_analytic_jets(self):
        x = np.array([[0., 0.], [.5, -1.2], [1.3, 1.7], [-1.4, .2]])
        t = .0001
        for model in product(("persp", "affine"), ("plane", "curve"),
                             ("lift", "slope", "mixed")):
            scene = Scene(*model)
            _, j, k = scene.project(x, t)
            det, inv, _, dlog = geometry(j, k)
            for i in range(2):
                xc = x + 1.e-20j * np.eye(2)[i]
                p1, j1, _ = scene.project(xc, t)
                np.testing.assert_allclose(p1.imag / 1.e-20, j[:, :, i], atol=2.e-14)
                np.testing.assert_allclose(j1.imag / 1.e-20, k[:, :, :, i], atol=2.e-14)
            np.testing.assert_allclose(j @ inv, np.tile(np.eye(2), (len(x), 1, 1)), atol=1.e-14)
            h, grad, curv = scene.surface(x, t)
            if model[0] == "persp":
                r = x + S * H * E
                depth = F + S * (x @ E) - h
                ell = H - h + (grad * r).sum(axis=1)
                exact = F**2 * R**3 * ell / depth**3
                d = np.einsum("nij,nj->ni", curv, r) / ell[:, None]
                d -= 3. * (S * E - grad) / depth[:, None]
            else:
                exact = R * (1. + S * (grad @ E))
                d = R * S * (curv @ E) / exact[:, None]
            np.testing.assert_allclose(det, exact, rtol=2.e-14)
            np.testing.assert_allclose(dlog, d, rtol=2.e-14, atol=1.e-14)

    def test_analytic_motion(self):
        for mode in ("lift", "mixed", "slope"):
            scene = Scene("persp", "curve", mode)
            for q in (np.zeros(2), np.array([.63, -.37])):
                x = scene.hit(q)
                h, grad, _ = scene.surface(x[None], 0.)
                g = scene.surface(x[None], 1., False)[0] - h[0]
                r = x + H * S * E
                dx = -r * g / (H - h[0] + grad[0] @ r)
                np.testing.assert_allclose(scene.hit(q, 1.e-20j).imag / 1.e-20, dx, atol=1.e-14)
                for width in (0., .12):
                    _, dc, _ = material(x, width, True)
                    measured = scene.truth(q, width, 1.e-20j)[0].imag / 1.e-20
                    self.assertAlmostEqual(measured, dc @ dx, places=13)

    def test_reflected_affine(self):
        x = np.array([[.2, .1], [-.4, .2], [.6, -.8], [-.2, .5]])
        c = np.array([.2, .3, .4, .8])
        area = np.array([1., 2., 5., .7])
        j = np.array([[.3, 1.2], [1.1, .6]])
        hit = np.array([.17, .24])
        q = j @ hit

        def project(xy, jets):
            p = xy @ j.T
            return (p, np.tile(j, (len(xy), 1, 1)),
                    np.zeros((len(xy), 2, 2, 2))) if jets else p

        out = predict(x, c, q, .26, project, area=area, ray=hit)
        w = area * np.exp(-.5 * np.sum(((x - hit) / .26)**2, axis=1))
        for value in out.values():
            self.assertAlmostEqual(value, c @ w / w.sum(), places=13)
        with self.assertRaises(ValueError):
            predict(x, c, q, .26, project, cutoff=.01)
        with self.assertRaises(ValueError):
            geometry(np.zeros((2, 2)), np.zeros((2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
