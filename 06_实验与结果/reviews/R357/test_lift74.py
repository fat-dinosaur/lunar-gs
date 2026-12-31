"""Analytic witnesses for R357. No photographs or reference surfaces required."""
from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "05_算法代码" / "ellipsoid_gs"))
import lift74 as m

CAM = dict(width=33, height=25, fx=100., fy=160., cx=16., cy=12., base=1.)
C = np.eye(2)*4
P = 12, 16


def file_of(**kw):
    buf = BytesIO()
    np.savez(buf, **kw)
    buf.seek(0)
    return buf


def axes(mu, sigma, opacity):
    values, vectors = np.linalg.eigh(sigma)
    vectors[:, 0] *= np.sign(np.linalg.det(vectors))
    quat = Rotation.from_matrix(vectors).as_quat()[[3, 0, 1, 2]]
    return np.array(mu, float), np.sqrt(values), quat, float(opacity)


def blob(u=16., v=12., d=10., grad=(0., 0.), t=1/12, alpha=.8, C=C):
    """Independent inverse Jacobian construction from desired image-space moments."""
    z = CAM["fx"]*CAM["base"]/d
    mu = z*np.array([(u-16)/100, (v-12)/160, 1])
    mat = np.diag([z/100, z/160, 0.])
    mat[:, 2] = -mu/d
    link = np.eye(3)
    link[2, :2] = grad
    block = np.zeros((3, 3))
    block[:2, :2], block[2, 2] = C, t
    A = mat @ link
    return axes(mu, A @ block @ A.T, alpha)


def pack(*items, scale=1.):
    data = {key: np.asarray(arr) for key, arr in zip(m._GEOMETRY, zip(*items), strict=True)}
    data["xyz"] *= scale
    data["scale"] *= scale
    return file_of(**data)


def run(*items):
    return m.lift(pack(*items), CAM)


def mixed(g=0.):
    a = np.exp(2/4.3)
    return [blob(18, d=11, grad=(g, 0), alpha=.25*a),
            blob(14, d=9, grad=(g, 0), alpha=a/3, t=3/12)]


class Geometry(unittest.TestCase):
    def test_manual_sign_and_axis_order(self):
        sigma = np.array([[1, 0, .5], [0, 1, 0], [.5, 0, 1]])
        a = axes([0, 0, 10], sigma, .7)
        maps, diag = m.lift_with_diagnostics(pack(a), CAM)
        for arr in maps.values():
            self.assertEqual(arr.shape, (25, 33, 2))
            self.assertEqual(arr.dtype, np.float32)
            assert_allclose(arr[P], [-.05, 0], atol=1e-7)
            self.assertAlmostEqual(4*(1-arr[P][0]), 4.2, places=6)
        # Constant centre depth does not contain the within-kernel slope.
        assert_allclose(diag["z"][12, 15:18], 10)
        # A sphere away from the principal ray need not have zero slope.
        sph = axes([10, 0, 10], np.eye(3), .8)
        assert_allclose(m.lift(pack(sph), dict(CAM, width=125))["volume"][12, 116],
                        [.05, 0], atol=1e-7)

    def test_asymmetric_camera_and_scale(self):
        g = (.27, -.34)
        a = blob(9, 8, grad=g, C=np.array([[5., -2.], [-2., 4.]]))
        x = run(a)
        y = m.lift(pack(a, scale=17), dict(CAM, base=17.))
        for key in x:
            assert_allclose(x[key][8, 9], g, atol=1e-7)
            assert_allclose(x[key], y[key], equal_nan=True, atol=1e-6)
        self.assertTrue(np.isnan(x["volume"][24, 32]).all())

    def test_schur_and_zero_thickness_witness(self):
        a = blob(13, 16, 10, (.25, -.12), .8)
        mu, scales, q, _ = a
        mat = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        cov = (mat * scales**2) @ mat.T
        r = mu/mu[2]
        J = np.array([[10., 0, -10*r[0]], [0, 16., -16*r[1]], [0, 0, -1.]])
        full = J @ cov @ J.T
        surface = cov - .8*np.outer(r, r)
        self.assertEqual(np.linalg.matrix_rank(surface, tol=1e-10), 2)
        flat = J @ surface @ J.T
        assert_allclose(full[:2], flat[:2], atol=1e-12)
        # Same centre, C, c, and g, vanishing residual.
        g = np.linalg.solve(full[:2, :2], full[:2, 2])
        self.assertAlmostEqual(float(flat[2, 2]-g@flat[:2, 2]), 0, places=11)
        *_, screen, cross, thick = m._project(m._geometry(pack(a)), m._camera(CAM))
        assert_allclose(screen[0], full[:2, :2], atol=1e-12)
        assert_allclose(cross[0], full[:2, 2], atol=1e-12)
        assert_allclose(thick, .8, atol=1e-12)
        assert_allclose(run(a)["volume"], run(blob(13, 16, 10, (.25, -.12), .02))["volume"],
                        atol=1e-6, equal_nan=True)

    def test_equal_and_unequal_thickness(self):
        # Equal visible weights, opposite slopes. A single constant depth image fits both.
        plus = blob(grad=(.3, -.6), alpha=1/3)
        minus = blob(grad=(-.3, .6), alpha=.5, t=3/12)
        x = run(plus, minus)
        assert_allclose(x["ablation"][P], 0, atol=1e-7)
        assert_allclose(x["volume"][P], [.1, -.2], atol=1e-7)
        # If the actual surface is the second plane, reweighting increases error.
        self.assertGreater(np.linalg.norm(x["volume"][P]-[-.3, .6]),
                           np.linalg.norm(x["ablation"][P]-[-.3, .6]))
        y = run(plus, blob(grad=(-.3, .6), alpha=.5))
        assert_allclose(y["volume"], y["ablation"], atol=1e-7, equal_nan=True)

    def test_mixed_false_slope(self):
        for g, vol, abl in [(0., 4/13, 1/3), (-.9, -1/26, 1/30)]:
            result = run(*mixed(g))
            assert_allclose(result["volume"][P], [vol, 0], atol=1e-7)
            assert_allclose(result["ablation"][P], [abl, 0], atol=1e-7)

    def test_coplanar(self):
        # Exact affine d over all components. The mean correction after windowing matters.
        g = [.2, -.1]
        scene = [blob(14, 13, 9.5, g, .04), blob(17, 11, 10.3, g, .8)]
        for arr in run(*scene).values():
            mask = np.isfinite(arr[..., 0])
            self.assertGreater(mask.sum(), 1)
            assert_allclose(arr[mask], np.broadcast_to(g, arr[mask].shape), atol=2e-7)

    def test_visibility_and_mixed_layers(self):
        near = blob(d=14, alpha=.4)
        far = blob(d=8, alpha=.8)
        maps, diag = m.lift_with_diagnostics(pack(far, near), CAM)
        self.assertAlmostEqual(diag["alpha"][P], .88)
        self.assertAlmostEqual(diag["z"][P], (.4*100/14+.48*100/8)/.88)
        self.assertAlmostEqual(diag["share"][P], .48/.88)
        for arr in maps.values():
            self.assertTrue(np.isnan(arr[P]).all())
        x = run(far, blob(d=14, grad=(.2, .1), alpha=.85))
        assert_allclose(x["volume"][P], [.2, .1], atol=1e-6)
        w, _ = m._transmittance(np.full(6, .91), np.array([0, 5]), 1e-4)
        assert_allclose(w, [.91, .91*.09, .91*.09**2, 0, 0, .91])

    def test_degenerate_and_empty_support(self):
        for item in [blob(C=np.diag([1e-6, 1.])), blob(alpha=.05),
                     blob(alpha=0.), blob(u=-100)]:
            for arr in run(item).values():
                self.assertTrue(np.isnan(arr).all())

    def test_nearer_median_on_half_weight(self):
        items = [blob(d=12, alpha=.20), blob(d=10, alpha=.0625), blob(d=8, alpha=.2)]
        maps, diag = m.lift_with_diagnostics(pack(*items), CAM)
        self.assertAlmostEqual(diag["alpha"][P], .4)
        self.assertAlmostEqual(diag["share"][P], .625)
        for x in maps.values():
            self.assertTrue(np.isnan(x[P]).all())

    def test_shared_rejection_and_float32_range(self):
        # The thin-component preference alone pushes one eigenvalue below the floor.
        thin = blob(alpha=1/3, C=np.diag([4e-5, 1.]))
        thick = blob(alpha=.5, C=np.diag([2e-4, 1.]), t=3/12)
        for x in run(thin, thick).values():
            self.assertTrue(np.isnan(x[P]).all())
        for x in run(thin, blob(alpha=.5, C=np.diag([2e-4, 1.]))).values():
            self.assertTrue(np.isfinite(x[P]).all())
        big = blob(grad=(.05, .05))
        for x in m.lift(pack(big), dict(CAM, base=1e40)).values():
            self.assertTrue(np.isnan(x[P]).all())

    def test_general_gaussian_product_oracle(self):
        # Multiply complete 3-D Gaussian densities by a 2-D likelihood in
        # information form, independently of the compact moment implementation.
        records = [
            (np.array([1., -.7, 11.]), np.array([[5., 2.], [2., 4.]]),
             np.array([.12, -.17]), .13, .55),
            (np.array([-.8, 1., 10.]), np.array([[3., -1.], [-1., 2.]]),
             np.array([-.08, .18]), .64, .61),
        ]
        items, means, covs, weights, precision = [], [], [], [], []
        trans = 1.
        for pos, screen, g, t, a in records:
            items.append(blob(pos[0]+16, pos[1]+12, pos[2], g, t, a, screen))
            sigma = np.empty((3, 3))
            sigma[:2, :2] = screen
            sigma[:2, 2] = sigma[2, :2] = screen @ g
            sigma[2, 2] = g @ screen @ g + t
            inv = np.linalg.inv(sigma)
            new = np.linalg.inv(inv + np.diag([.25, .25, 0]))
            means.append(new @ inv @ pos)
            covs.append(new)
            xy = pos[:2]
            opacity = a*np.exp(-.5*xy@np.linalg.solve(screen+.3*np.eye(2), xy))
            weights.append(trans*opacity)
            trans *= 1-opacity
            precision.append(1/(1+12*t))
        maps = run(*items)
        for key, factor in (("volume", precision), ("ablation", 1.)):
            w = np.array(weights)*factor
            mean = np.average(means, axis=0, weights=w)
            scatter = [s+np.outer(x-mean, x-mean) for x, s in zip(means, covs)]
            total = np.average(scatter, axis=0, weights=w)
            expected = np.linalg.solve(total[:2, :2], total[:2, 2])
            assert_allclose(maps[key][P], expected, rtol=0, atol=2e-8)

    def test_tiles_do_not_change_results(self):
        items = mixed()+[blob(2, 9, d=12), blob(1, 20, d=12), blob(8, 4, d=7)]
        a, diag_a = m._lift(pack(*items), CAM, True, 32)
        z, diag_z = m._lift(pack(*items), CAM, True, 1_000_000)
        for k in a:
            assert_array_equal(a[k], z[k])
            assert_array_equal(np.isnan(a[k][..., 0]), np.isnan(a[k][..., 1]))
        assert_array_equal(np.isnan(a["volume"]), np.isnan(a["ablation"]))
        for k in diag_a:
            assert_array_equal(diag_a[k], diag_z[k])

    def test_bad_inputs(self):
        for key, val in (("width", 7.5), ("fx", 0), ("cy", np.nan), ("base", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.lift(pack(blob()), {**CAM, key: val})
        for i, val in enumerate(([0, 0, -1.], [0., 1., 2.], [1., 0, 0, 1.], np.inf)):
            a = list(blob())
            a[i] = val
            with self.assertRaises(ValueError):
                run(tuple(a))


if __name__ == "__main__":
    unittest.main(verbosity=2)
