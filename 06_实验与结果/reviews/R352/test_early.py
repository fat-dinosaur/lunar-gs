"""R352 的小数组反证与提议输出指纹。不依赖实拍或参考文件。"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import hashlib
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import early as e

# 只保留已静态审阅的原参考程序在 31 个小数组上的数值输出指纹。
GOLD = "5c89e9e081a60967cec3a253fe25cd68276a6914734a1b0b2a1a25d4f32115a5"


def nine():
    c = np.full((1, 9, 10), .030)
    c[0, :2, 2] = .005
    c[0, 2:5, 2] = .006
    c[0, 2:5, 8] = .0055
    c[0, 5:8] = .025
    c[0, 5:8, 8] = .021
    c[0, 8] = np.inf
    return c


def cases():
    yield nine()
    rng = np.random.default_rng(352)
    sizes = [(1, 9, 10), (13, 15, 19), (25, 8, 11), (16, 3, 304), (7, 10, 6)]
    for dtype in (np.float32, np.float64):
        for i in range(15):
            h, w, n = sizes[i % len(sizes)]
            c = rng.uniform(0, .04, (h, w, n)).astype(dtype)
            c[:, :, n//2] = .002
            valid = rng.random(c.shape) > .25
            valid[:, 1] = False
            c[0, 3 % w] = .01
            yield np.where(valid, c, np.inf)


class Early(unittest.TestCase):
    def test_reference(self):
        digest = hashlib.sha256()
        for c in cases():
            with np.errstate(invalid="raise", divide="raise"):
                ans = e.choose(c, band=12, trace=True)
                for x, dtype in zip(ans, ("<i4", "u1", "<f8", "<f8"), strict=True):
                    digest.update(x.astype(dtype).tobytes())
                for band in (1, 3):
                    other = e.choose(c, band=band, trace=True)
                    for a, b in zip(ans, other, strict=True):
                        assert_array_equal(a, b)
        self.assertEqual(digest.hexdigest(), GOLD)

    def test_nine(self):
        c = nine()
        d, tier, alpha, score = e.choose(c, trace=True)
        assert_array_equal(e.prior.aggregate(c).argmin(-1)[0, :8], [2]*2 + [8]*6)
        assert_array_equal(d[0, :8], [2]*7 + [8])
        assert_array_equal(tier[0], [1]*5 + [2]*3 + [0])
        assert_allclose(alpha[0, 5:], [.18, .18, .18, 0])
        assert_allclose(score[0, 7, [2, 8]], [.025, .0248182201875], atol=1e-12, rtol=0)
        self.assertTrue(np.isinf(score[0, 8]).all())

    def test_legacy_half_weight(self):
        # 完整标签，两个邻居相同，只有水平路径抬高中心的 8。
        c = np.full((1, 3, 10), .03)
        c[0, :, 2] = [0, .004, 0]
        c[0, :, 8] = [.006, 0, .006]
        authentic = e.prior.aggregate(c)
        simplified = c + 2*(authentic-c)
        self.assertEqual(authentic[0, 1].argmin(), 8)
        self.assertEqual(simplified[0, 1].argmin(), 2)

    def test_drop_is_per_label(self):
        m = np.array([[1, 2, 5], [2, 2, 1], [3, 1, 2], [7, 8, 9]], float)[:, None, :]
        w = np.array([[.8], [.7], [.6], [.05]])
        avg, total = e.trim(m, w)
        # 标签0去第三路。标签1最大值并列取首路。标签2也去首路。
        assert_allclose(total, [[1.55, 1.35, 1.35]])
        assert_allclose(avg*total, [[.8+1.4+.35, 1.4+.6+.4, .7+1.2+.45]])
        w[2] = .05
        _, total = e.trim(m, w)
        assert_allclose(total, [[1.6]*3])

    def test_drop_raw_not_product(self):
        m = np.array([1., 2., 3., 4.])[:, None, None]
        w = np.array([.9, .8, .7, .06])[:, None]
        avg, total = e.trim(m, w)
        assert_allclose(total, [[2.4]])
        assert_allclose(avg*total, [[.9+1.6+2.1]])

    def test_tier_bounds(self):
        c = np.array([[.01, .005, .01], [.03, .020, .03], [.032, .031, .032],
                      [.032, .031, .032], [np.inf]*3])
        weight = np.zeros_like(c)
        weight[2, 1] = .25
        weight[3, 1] = .24999
        _, tier, opacity, _ = e.select_row(c, c.min(1), np.zeros_like(c), weight)
        assert_array_equal(tier, [1, 1, 2, 0, 0])
        assert_allclose(opacity, [.38125, .25, .18, 0, 0])

    def test_no_right_check(self):
        c = np.full((1, 15, 10), np.inf)
        c[0, [6, 12]] = .03
        c[0, 6, 2] = c[0, 12, 8] = .005
        k, t, _, _ = e.choose(c)
        assert_array_equal(t[0, [6, 12]], [1, 1])
        assert_array_equal(np.array([6, 12])-k[0, [6, 12]], [4, 4])

    def test_no_support(self):
        c = np.full((3, 7, 10), np.inf)
        c[1, 0, :] = .03
        c[1, 0, 2] = .005
        c[1, 2, 7] = .03
        c[2, 4, 1:3] = [.003, .006]
        _, gamma = e.confidence(c)
        assert_allclose(gamma[1, :3], [.75, 0, 0])
        _, t, _, _ = e.choose(c)
        self.assertEqual(t[1, 2], 0)
        self.assertTrue((t[~np.isfinite(c).any(-1)] == 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
