"""Analytic counterexamples and finite-difference checks for R236."""

import unittest

import numpy as np

from terrain_splat.tangent import stereo_tangent


CAM = dict(fx=4.0, fy=8.0, cx=0.0, cy=0.0, baseline=1.0, sigma_px=1.0)


def _close(actual, expected, tol=1e-12):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def _jacobian(func, x, h=1e-5):
    return np.column_stack([
        (func(x + h * e) - func(x - h * e)) / (2 * h) for e in np.eye(x.size)
    ])


class TestStereoTangent(unittest.TestCase):
    def test_raw_xyz_difference_fails_even_on_a_plane(self):
        # Z = 4 - 2X, so inverse depth (and here disparity) is affine in u.
        def point(u, v):
            return 4 / (1 + u / 2) * np.array([u / 4, v / 8, 1])

        raw = np.column_stack([
            point(1, 0) - point(-1, 0), point(0, 1) - point(0, -1)
        ]) / 2
        g = stereo_tangent([0, 0], 4, [-2, 0], **CAM)
        _close(g.tangents, [[1, 0], [0, 0.5], [-2, 0]])
        _close(g.jac_left @ raw, np.diag([4/3, 1]))
        _close(g.jac_right @ raw, np.diag([2/3, 1]))
        _close(g.jac_left @ raw @ raw.T @ g.jac_left.T, np.diag([16/9, 1]))
        _close(g.jac_right @ raw @ raw.T @ g.jac_right.T, np.diag([4/9, 1]))
        _close(g.cov_left, np.eye(2))
        _close(g.cov_right, np.diag([1/4, 1]))
        _close(raw @ np.diag([3/4, 1]), g.tangents)

        # Even with the chain rule, a biased depth derivative affects the right.
        estimate = stereo_tangent([0, 0], 4, raw[2], **CAM)
        _close(estimate.jac_left @ estimate.tangents, np.eye(2))
        _close(estimate.warp, np.diag([1/3, 1]))

    def test_world_plane_slopes_off_axis(self):
        # Z = z0 + a X + b Y. Its disparity is affine in left coordinates.
        a, b, z0 = 0.25, -0.5, 7.0
        uv = np.array([5, 3])
        den = 1 - a * uv[0] / 4 - b * uv[1] / 8
        z = z0 / den
        dz = z / den * np.array([a / 4, b / 8])
        g = stereo_tangent(uv, z, dz, **CAM)
        normal = np.array([-a, -b, 1])
        _close(normal @ g.xyz, z0)
        _close(normal @ g.tangents, [0, 0])
        _close(normal @ g.cov3, np.zeros(3))
        _close(g.disparity_gradient, -np.array([a, b / 2]) / z0)
        _close(g.jac_right @ g.tangents, g.warp)

    def test_nonlinear_surface_both_camera_jacobians(self):
        uv = np.array([125.125, 37.75])
        center = np.array([78.5, 59.75])
        focal = np.array([725.0, 702.0])
        grad = np.array([0.003, -0.012])
        shift = np.array([0.45, 0, 0])

        def surface(p):
            q = p - uv
            z = 8.125 + grad @ q + 0.002 * (q @ q)
            return z * np.r_[(p - center) / focal, 1.0]

        def project(x):
            return center + focal * x[:2] / x[2]

        def right(x):
            return project(x - shift)

        g = stereo_tangent(
            uv, 8.125, grad, fx=focal[0], fy=focal[1], cx=center[0],
            cy=center[1], baseline=shift[0], sigma_px=0.6,
        )
        _close(g.xyz, surface(uv))
        _close(g.uv_right, right(surface(uv)))
        _close(g.tangents, _jacobian(surface, uv), 1e-7)
        _close(g.jac_left, _jacobian(project, g.xyz), 1e-7)
        _close(g.jac_right, _jacobian(right, g.xyz), 1e-7)
        _close(g.warp, _jacobian(lambda p: right(surface(p)), uv), 1e-7)

    def test_batched_covariances_and_shear(self):
        uv = np.array([[[2, -1]], [[-3, 1]]])
        z = np.array([[2, 5, 6], [4, 3, 8]])
        grad = np.array([[0, 0], [0.25, -0.5], [-2, 1]])
        g = stereo_tangent(uv, z, grad, **(CAM | {"sigma_px": 0.7}))
        expected = np.broadcast_to(0.7**2 * np.eye(2), (2, 3, 2, 2))
        self.assertEqual(g.xyz.shape, (2, 3, 3))
        _close(g.cov_left, expected)
        _close(g.obs_left, g.cov_left)
        _close(g.obs_right, g.cov_right)
        _close(g.uv_right[..., 0], uv[..., 0] - 4 / z)
        _close(g.jac_left @ g.tangents, np.broadcast_to(np.eye(2), expected.shape))
        _close(g.jac_right @ g.tangents, g.warp)
        _close(g.jac_left @ g.cov3 @ g.jac_left.swapaxes(-1, -2), expected)
        _close(g.jac_right @ g.cov3 @ g.jac_right.swapaxes(-1, -2), g.cov_right)
        _close(g.cov_right[..., 0, 1], 0.7**2 * 4 * grad[:, 1] / z**2)
        _close(np.linalg.det(g.cov_right), 0.7**4 * (1 + 4 * grad[:, 0] / z**2)**2)
        self.assertTrue(np.all(np.linalg.matrix_rank(g.cov3) == 2))

    def test_sensor_blur_stays_in_its_own_image(self):
        eye = np.eye(2)
        g = stereo_tangent(
            [0, 0], 4, [-2, 0], **CAM, left_psf_cov=eye, right_psf_cov=eye
        )
        _close(g.obs_left, 2 * eye)
        _close(g.obs_right, np.diag([1.25, 2]))
        transported = g.warp @ g.obs_left @ g.warp.T
        _close(transported, np.diag([0.5, 2]))
        _close(transported + eye, np.diag([1.5, 3]))

        left = np.array([[0.25, 0.125], [0.125, 0.5]])
        right = np.array([[[1, 7], [7, 49]], [[0, 0], [0, 0]]])
        batch = stereo_tangent(
            [1, 2], [4, 5], [0, 0], **CAM, left_psf_cov=left, right_psf_cov=right
        )
        _close(batch.obs_left, batch.cov_left + left)
        _close(batch.obs_right, batch.cov_right + right)

    def test_rank_loss_and_orientation_are_not_hidden_by_the_psf(self):
        g = stereo_tangent(
            [0, 0], 4, [[0, 0], [-4, -2], [-8, 0]], **CAM, right_psf_cov=np.eye(2)
        )
        _close(np.linalg.det(g.warp), [1, 0, -1])
        _close(g.cov_right[0], g.cov_right[2])
        self.assertEqual(np.linalg.matrix_rank(g.cov_right[1]), 1)
        self.assertEqual(np.linalg.matrix_rank(g.obs_right[1]), 2)

    def test_local_rank_does_not_resolve_occlusion(self):
        g = stereo_tangent([[0, 0], [1, 0]], [4, 2], [0, 0], **CAM)
        _close(g.uv_right, [[-1, 0], [-1, 0]])
        _close(np.linalg.det(g.warp), [1, 1])
        self.assertLess(g.xyz[1, 2], g.xyz[0, 2])

    def test_zero_baseline(self):
        g = stereo_tangent([7, 3], 4, [12, -19], **(CAM | {"baseline": 0}))
        _close(g.jac_left, g.jac_right)
        _close(g.cov_left, g.cov_right)
        _close(g.warp, np.eye(2))

    def test_reject_invalid_samples_and_kernels(self):
        valid = dict(uv=[1, 2], depth=4, depth_gradient=[-2, 0], **CAM)
        for changes in (
            dict(uv=[0]), dict(uv=[np.nan, 0]), dict(depth=0), dict(depth=-1),
            dict(depth_gradient=[0]), dict(depth_gradient=[np.inf, 0]),
            dict(fx=0), dict(fy=-1), dict(cx=np.nan), dict(cy=np.inf),
            dict(baseline=-1), dict(sigma_px=0), dict(left_psf_cov=[1, 1]),
            dict(left_psf_cov=[[1, 1], [0, 1]]),
            dict(right_psf_cov=[[1, 2], [2, 1]]),
            dict(right_psf_cov=[[-1, 0], [0, 0]]),
            dict(right_psf_cov=[[0, 1e-15], [1e-15, 1]]),
            dict(right_psf_cov=[[np.nan, 0], [0, 1]]),
            dict(right_psf_cov=np.ones((2, 2, 2))),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                stereo_tangent(**(valid | changes))


if __name__ == "__main__":
    unittest.main()
