"""Analytic fixtures independent of the Zenodo files."""
from dataclasses import replace
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import np, Camera, R, cap, separated, gaps, norm
from adapter import anchors, make_tile, HALF, CENTER, N
from reserve import Reserve
from score import grid_reference, native_prediction, native_support, raster

K = np.array([[618., 0., 256.], [0., 618., 256.], [0., 0., 1.]])
P = np.array([0., 0., -R])


def pair(x=0.):
    return [Camera(K, np.eye(3), P+[x+d, 0., -6000.]) for d in (-500., 500.)]


class Check(unittest.TestCase):
    def test_analytical_elevation_and_native_depth(self):
        cams = pair()
        tile = make_tile(cams, P)
        v, u = np.mgrid[:512, :512]
        x, y = (u-255.5)/618., (v-255.5)/618.
        xy = tile.grid()
        h = .22*xy[..., 0]-.12*xy[..., 1]+4.25
        for a in cams:
            z = (6000.-.22*a.C[0]-4.25)/(1+.22*x-.12*y)
            np.testing.assert_allclose(grid_reference(a, tile, z), h[10:30, 10:30], atol=1e-7)
            valid = native_support(a, tile, z.shape)
            self.assertGreater(valid.sum(), 300)
            pred = native_prediction(a, tile, h, z.shape)
            np.testing.assert_allclose(pred[valid], z[valid], atol=1e-7)

    def test_rectification_and_bound(self):
        cams = pair()
        tile = make_tile(cams, P)
        xy = tile.grid(20)
        for j, a in enumerate(cams):
            for height in np.linspace(-HALF, HALF, 9)*tile.g:
                p = tile.xyz(xy, height)
                # Intersect the camera-to-point line with world z=-R.
                ratio = (-R-a.C[2])/(p[..., 2]-a.C[2])
                q = a.C+ratio[..., None]*(p-a.C)
                actual = np.stack([q[..., 0]*np.cos(tile.angles[j]), q[..., 1]], axis=-1)
                exact = tile.virtual(xy, height, j)
                np.testing.assert_allclose(exact, actual/tile.g+CENTER, atol=1e-9)
                error = norm(exact-tile.virtual(xy, height, j, False))
                self.assertLessEqual(error.max(), tile.bound()+1.e-9)
        self.assertEqual(tile.rectification(cams)[0].shape, (N, N, 2))

    def test_reprojection_gate(self):
        cams = pair()
        uv = np.array([a.project(P)[0] for a in cams])
        _, origin, residual = next(anchors(cams, [uv]))
        np.testing.assert_allclose(origin, P, atol=1e-8)
        self.assertLess(residual, 1e-7)
        uv[1, 1] += 8.
        self.assertFalse(list(anchors(cams, [uv])))

    def test_no_interpolation_across_missing_cell(self):
        uv = np.array([[[0., 0.], [2., 0.]], [[0., 2.], [2., 2.]]])
        v = np.array([[1., 2.], [3., np.nan]])
        self.assertTrue(np.isnan(raster(uv, v, (3, 3))).all())
        v[1, 1] = 4.
        self.assertAlmostEqual(raster(uv, v, (3, 3))[1, 1], 2.5)

    def test_separation_guard(self):
        cams = pair()
        pool = [cap(a) for a in cams]
        self.assertFalse(separated([None], pool))
        self.assertFalse(separated(pool, pool))
        self.assertTrue(separated([cap(a) for a in pair(100000.)], pool))
        state = Reserve([dict(poses=[a.identity() for a in cams], caps=pool)])
        self.assertEqual(state.consider("flip", cams[::-1]*3), "reused_pose")
        self.assertEqual(state.consider("close", pair(1.)*3), "insufficient_separation")
        self.assertEqual(state.consider("far", pair(100000.)*3), "accepted_camera_only")
        self.assertEqual(state.consider("near_far", pair(100025.)*3), "insufficient_separation")
        self.assertEqual(state.consider("partial", cams), "incomplete")
        self.assertEqual(state.consider("bad", cams+cams[::-1]*2), "bad_replicates")
        self.assertEqual(state.consider("K", pair(200000.)*2+
                                        [replace(a, K=K*2) for a in pair(200000.)]), "changed_intrinsics")

    def test_south_polar_polygon_encloses_true_surface_hits(self):
        v, u = np.mgrid[:512:19, :512:19]
        for a in pair(30000.):
            data = cap(a)
            q = a.rays(np.column_stack((u.ravel(), v.ravel())))
            d = -(q@a.C)
            z = (d-np.sqrt(d*d-(a.C@a.C-R**2)*norm(q)**2))/norm(q)**2
            xyz = a.C+z[:, None]*q
            projected = R*xyz[:, :2]/-xyz[:, 2:]
            self.assertTrue((gaps(data["polygon_m"], projected) <= 1e-6).all())


if __name__ == "__main__":
    unittest.main()
