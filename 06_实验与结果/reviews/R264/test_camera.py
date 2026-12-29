"""Camera checks use synthetic points and public E042 parameters only."""
import json
import unittest
from pathlib import Path

import numpy as np

from camera import camera_from_a, epipolar_px, project, relative, unproject

RECORD = Path(__file__).resolve().parents[2] / 'records/E042'
POSES = json.loads((RECORD / 'poses.json').read_bytes())
META = json.loads((RECORD / 'predictions.json').read_bytes())
K = np.array(META['K'])
BASELINE = META['baseline_m']


class Cameras(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[.9, .1, 3.5], [-.3, -.5, 4.3], [.2, .2, 2.7]])
        self.uv, self.z = project(self.xyz, np.eye(4), K)

    def test_axial_depth_and_negative_z(self):
        np.testing.assert_allclose(unproject(self.uv, self.z, K), self.xyz, atol=1e-12)
        uv, z = project([[1., 0., -2.], [0., 0., 0.]], np.eye(4), K)
        np.testing.assert_array_equal(z, [-2., 0.])
        self.assertTrue(np.isnan(uv).all())

    def test_stereo_sign_and_symmetric_distance(self):
        right = camera_from_a(POSES, 'A', 'R', 'pooled', BASELINE)
        uv, _ = project(self.xyz, right, K)
        np.testing.assert_allclose(self.uv[:, 0] - uv[:, 0], K[0, 0] * BASELINE / self.z)
        np.testing.assert_allclose(epipolar_px(self.uv, uv + [4, -2], right, K), 2.)
        self.assertTrue(np.isinf(epipolar_px(self.uv, uv, np.eye(4), K)).all())

    def test_all_cameras(self):
        for lamp in ('30', '270', 'pooled'):
            for s in 'BC':
                mat = camera_from_a(POSES, s, 'L', lamp, BASELINE)
                np.testing.assert_allclose(np.linalg.inv(mat)[:3, 3],
                                           POSES[s][lamp]['center_in_source_m'], atol=1e-12)
                left, z = project(self.xyz, mat, K)
                right, _ = project(self.xyz, camera_from_a(POSES, s, 'R', lamp, BASELINE), K)
                np.testing.assert_allclose(left[:, 0] - right[:, 0], K[0, 0] * BASELINE / z)
                np.testing.assert_allclose(left[:, 1], right[:, 1])
            for eye in 'LR':
                b, c = [camera_from_a(POSES, s, eye, lamp, BASELINE) for s in 'BC']
                source, zs = project(self.xyz, b, K)
                target, zt = project(self.xyz, c, K)
                bc = relative(b, c)
                uv, z = project(unproject(source, zs, K), bc, K)
                np.testing.assert_allclose(uv, target, atol=1e-10)
                np.testing.assert_allclose(z, zt, atol=1e-12)
                np.testing.assert_allclose(epipolar_px(source, target, bc, K), 0, atol=1e-9)
                bad_scale = bc.copy()
                bad_scale[:3, 3] *= .8
                np.testing.assert_allclose(epipolar_px(source, target, bad_scale, K), 0, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
