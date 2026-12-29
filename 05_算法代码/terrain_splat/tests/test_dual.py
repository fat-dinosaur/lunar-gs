import unittest
import importlib.util
import numpy as np

from terrain_splat import dual

class TestDual(unittest.TestCase):
    def test_empty_sparse_and_offsets(self):
        empty = np.full((6, 7), np.nan)
        camera = dual.Camera(200, 300, 2.5, 3.1, .2)
        a = empty.copy()
        uv, cloud = dual.fit(a, a).surface(camera)
        self.assertEqual(uv.shape, (0, 2))
        self.assertEqual(cloud.covariance.shape, (0, 3, 3))
        a[2, 5] = 10
        field = dual.fit(a, empty)
        np.testing.assert_equal(dual.readout(field), a)
        uv, cloud = field.surface(camera, row=17, col=21)
        np.testing.assert_equal(uv, [[26, 19]])
        np.testing.assert_allclose(cloud.xyz, [[23.5/50, 15.9/75, 4.]])
        self.assertEqual(np.linalg.matrix_rank(cloud.covariance[0]), 2)

    def test_slope_and_symmetry(self):
        y, x = np.indices((21, 19))
        a = 32. + x*.12 - y*.05
        b = a + .38
        f = dual.fit(a, b)
        g = dual.fit(b, a)
        for k in vars(f):
            np.testing.assert_array_equal(getattr(f,k), getattr(g,k))
        # Closed form on an unbroken plane. The ridge shrinks the gradient,
        # so opposite projected neighbours do not exactly cancel.
        u = np.arange(-3,4)
        xx = np.average(u*u, weights=np.exp(-u*u/8))
        shrink = xx/(xx+1/16)
        np.testing.assert_allclose(f.slope[10,10], np.array([.12,-.05])*shrink, atol=1e-14)
        c = a[6:-6, 6:-6]+.19
        num, den = np.zeros_like(c), np.zeros_like(c)
        for i in (-1,0,1):
            for j in (-1,0,1):
                change = i*.12-j*.05
                pred = c+(1-shrink)*change
                w = np.exp(-(i*i+j*j)/(xx+.5)*((c+change)/pred)**2)
                num += w*pred
                den += w
        np.testing.assert_allclose(dual.readout(f)[6:-6,6:-6],num/den,rtol=0,atol=5e-14)
        np.testing.assert_allclose(dual.readout(f, radius=0), f.center)

    def test_repair_and_boundaries(self):
        a = np.full((9, 11), 20.)
        a[4, 5] = 14.
        a[0, 2] = 28.
        a[:, 8:] = 40.
        b = np.full_like(a, np.nan)
        f = dual.fit(a, b)
        self.assertEqual(int(f.moved.sum()), 1)
        self.assertEqual(dual.fit(a,b,repair=False).anchor[4,5], 14.)
        truth = a.copy()
        truth[4,5] = 20.
        for k in ('compact','equal','gaussian','round'):
            np.testing.assert_array_equal(dual.readout(f,kernel=k), truth)

    def test_window_is_exact(self):
        rng = np.random.default_rng(9461)
        a, b = rng.uniform(1., 6., size=(2, 43, 28))
        a[rng.random(a.shape) < .21] = np.nan
        b[rng.random(b.shape) < .32] = np.nan
        full = dual.fit(a, b)
        for r in range(3):
            g = dual.readout(full, radius=r)
            h = r+4
            d = dual.readout(dual.fit(a[20-h:31+h], b[20-h:31+h]), radius=r)
            np.testing.assert_array_equal(g[20:31], d[h:-h])
            np.testing.assert_equal(np.isfinite(g), np.isfinite(a) | np.isfinite(b))
            self.assertGreater(np.nanmin(g), 0.)

    def test_reject(self):
        a = np.ones((3, 3))
        for invalid in (a[:,0], a*0, a*np.inf, a*1j):
            with self.assertRaises(ValueError):
                dual.fit(a, invalid)
        with self.assertRaises(ValueError):
            dual.Camera(0, 1, 1, 1, .1)
        with self.assertRaises(ValueError):
            dual.fit(a,a).surface(dual.Camera(10,10,1,1,1), select=a)
        with self.assertRaises(ValueError):
            dual.readout(dual.fit(a,a), kernel='undefined')

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "optional OpenCV")
    def test_rectified_images(self):
        rng = np.random.default_rng(190)
        a = rng.integers(0,4096,(2,60,136),np.uint16)
        b = np.zeros_like(a)
        b[:,:,:-12] = a[:,:,12:]
        ok = np.ones_like(a, dtype=bool)
        f = dual.reconstruct(a, b, ok, ok, minimum=1, count=32)
        out = dual.readout(f)[6:-6,44:108]
        self.assertGreater(np.mean(np.abs(out-12) < .1), .98)
        with self.assertRaises(ValueError):
            dual.reconstruct(a.astype(float), b, ok, ok, minimum=1,count=32)
