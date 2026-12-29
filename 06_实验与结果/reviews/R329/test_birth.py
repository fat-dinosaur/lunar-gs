"""R329 合成验收。无需观测文件，可独立运行。"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

from io import BytesIO
import unittest

import cv2
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import birth as b

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def rotations(quat):
    w, x, y, z = quat.astype(float).T
    return np.stack([
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ], axis=-1).reshape(-1, 3, 3)


def linked_covariance(xyz):
    """左右独立透视的联合雅可比，保留跨眼项。"""
    x, y, z = xyz.T
    j = np.zeros((len(z), 4, 3))
    j[:, 0, 0] = j[:, 2, 0] = j[:, 1, 1] = j[:, 3, 1] = b.F / z
    j[:, 0, 2] = -b.F * x / z**2
    j[:, 2, 2] = -b.F * (x - b.B) / z**2
    j[:, 1, 2] = j[:, 3, 2] = -b.F * y / z**2
    return j


def verify_field(field, pair, picks):
    # 不调用生成器的分解或投影。对保留的每一行重建四维联合二阶矩。
    u, v, d, g, gap = [picks[k][picks["keep"]].astype(float)
                       for k in ("u", "v", "d", "slope2", "gap")]
    g /= 2
    n = len(u)
    shapes = {"xyz": (n, 3), "scale": (n, 3), "quat": (n, 4),
              "gray": (n,), "alpha": (n,)}
    if not 0 < n <= 90000 or set(field) != set(shapes):
        raise AssertionError("字段或场规模错误")
    for k, shape in shapes.items():
        a = field[k]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise AssertionError(k)
    xyz, scale, quat = (field[k].astype(float) for k in ("xyz", "scale", "quat"))
    if (np.any(scale <= 0) or np.any(np.diff(scale, axis=1) > 0)
            or np.any(quat[:, 0] < 0) or np.any(xyz[:, 2] <= 0)
            or np.any((d < 64) | (d > 367))
            or any(np.any((field[k] < 0) | (field[k] > 1)) for k in ("gray", "alpha"))):
        raise AssertionError("范围")
    assert_allclose(np.linalg.norm(quat, axis=1), 1, rtol=0, atol=1e-7)
    x, y, z = xyz.T
    projected = np.array([b.F*x/z + b.CX, b.F*y/z + b.CY,
                          b.F*(x-b.B)/z + b.CX])
    target = np.array([u, v, u-d])
    assert_allclose(projected, target, atol=1e-4, rtol=0)
    r = rotations(quat)
    assert_allclose(np.linalg.det(r), 1, rtol=0, atol=5e-7)
    f = linked_covariance(xyz) @ (r * scale[:, None, :])
    actual = f @ f.transpose(0, 2, 1)
    expected = np.zeros_like(actual)
    expected[:, 0, 0] = expected[:, 0, 2] = expected[:, 2, 0] = 4
    expected[:, 1, 1] = expected[:, 1, 3] = expected[:, 3, 1] = expected[:, 3, 3] = 4
    expected[:, 2, 1] = expected[:, 1, 2] = -4*g
    expected[:, 2, 3] = expected[:, 3, 2] = -4*g
    expected[:, 2, 2] = 4 + 4*g*g + 1/3
    assert_allclose(actual, expected, atol=1e-4, rtol=0)
    assert_allclose(field["alpha"], 0.15+0.45*gap, rtol=0, atol=1e-7)
    u, v, d = u.astype(int), v.astype(int), d.astype(int)
    assert_array_equal(field["gray"], (pair[0][v, u] + pair[1][v, u-d])/2)
    return {"max_center_error_px": float(np.abs(projected-target).max()),
            "max_joint_covariance_error_px2": float(np.abs(actual-expected).max())}


def synthetic(slope=0):
    rng = np.random.default_rng(329)
    left = rng.uniform(0.2, 0.8, (49, 560)).astype(np.float32)
    right = np.zeros_like(left)
    ds = 140 + slope * (np.arange(len(left)) - 24)
    for y, d in enumerate(ds):
        right[y, :-d] = left[y, d:]
    ok = np.ones_like(left, bool)
    return (left, right, ok, ok.copy()), ds


def oracle(left, right, u, v, d, g, solid):
    # 在三维中逐点扰动，分别用两台相机的雅可比投影，不调用程序中的移位滤波。
    z = b.F * b.B / d
    point = z * np.array([(u-b.CX)/b.F, (v-b.CY)/b.F, 1])
    j = linked_covariance(point[None])[0]
    value = 0.
    for p, wp in zip(range(-4, 5), [1, 2, 3, 4, 5, 4, 3, 2, 1]):
        for q, wq in zip(range(-4, 5, 2), [1, 4, 6, 4, 1]):
            for e, we in ([(0, 6)] if not solid else [(-1, 1), (0, 4), (1, 1)]):
                delta = np.array([p, q, 0.]) * z/b.F - point * ((g*q+e)/d)
                uv = j @ delta + [u, v, u-d, v]
                if np.max(np.abs(uv - np.rint(uv))) > 1e-9:
                    raise AssertionError("求积位置")
                a, y, c, t = np.rint(uv).astype(int)
                diff = abs(float(left[y, a])-right[t, c])
                dx = float(left[y, a+1])-left[y, a-1]
                dy = float(right[t, c+1])-right[t, c-1]
                value += wp*wq*we*(0.5*min(diff, .08)+min(abs(dx-dy)/2, .06))
    return value / (25*16*6)


def flips():
    # 同一真实斜坡在窗口外有跳变，错误的另一个斜坡存在极小亮度偏差。
    left = np.full((17, 277), 0.1, np.float32)
    right = np.full_like(left, 0.1)
    u = 221
    k = np.arange(-10, 11)
    left[:, u+k] = 0.5 + k * 0.01
    right[:, u-150+k] = 0.5 + k * 0.01
    right[:, u-150+np.array([-6, 6])] = 0.9
    right[:, u-100+k] = 0.501 + k * 0.01
    ok = np.ones_like(left, bool)
    results = {}
    for kernel in ("solid", "sheet"):
        src = b.compete(left, right, ok, ok, kernel)[0]
        results[kernel] = [int(src.disp[1, u]), float(src.best[1, u]),
                           float(src.alt[1, u])]
    return results


class R329Test(unittest.TestCase):
    def test_camera_and_input(self):
        image = np.broadcast_to(np.uint16(4095), (1216, 1936))
        mask = np.broadcast_to(True, image.shape)
        data = dict(left=image, right=image, valid_left=mask, valid_right=mask,
                    K=b.K_FULL.copy(), baseline_m=np.asarray(b.B))
        b.check_inputs(data)
        self.assertEqual(image[b.CROP].shape, (385, 1281))
        for key, bad in [
            ("left", image.T), ("left", mask), ("right", image + np.uint16(1)),
            ("valid_left", image), ("valid_right", ~mask),
            ("K", data["K"][:, :2]), ("K", data["K"] + 1e-6),
            ("K", data["K"] + np.nan), ("K", data["K"].astype("f")),
            ("baseline_m", np.asarray([b.B])), ("baseline_m", np.asarray(-b.B)),
            ("baseline_m", np.asarray(np.inf)), ("baseline_m", np.asarray(b.B+1e-7)),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                b.check_inputs({**data, key: bad})
        with self.assertRaises(KeyError):
            b.check_inputs({k: v for k, v in data.items() if k != "right"})
        with self.assertRaisesRegex(ValueError, "E044"):
            b.load(__file__)

    def test_invalid_parameters(self):
        pair, _ = synthetic()
        for value in (np.nan, np.inf, -0.01, 1.01):
            left = pair[0].copy()
            left[10, 110] = value
            with self.assertRaises(ValueError):
                b.compete(left, *pair[1:], "solid")
        with self.assertRaises(ValueError):
            b.compete(*pair, "x")
        with self.assertRaises(ValueError):
            b.compete(*pair[:3], pair[3].astype("i"), "solid")
        with self.assertRaises(ValueError):
            b.compete(*(x[:, :75] for x in pair), "sheet")
        with self.assertRaises(ValueError):
            b.axes(np.diag([0, 1, 1])[None])

    def test_projection(self):
        pair, _ = synthetic()
        left, right, ml, mr = pair
        dl = b.prepare(left, ml, 5)[0]
        dr = b.prepare(right, mr, 10)[0]
        for kernel in ("solid", "sheet"):
            for d in [64, 140, 367]:
                _, cost, angle = next(b.sweep(left, right, dl, dr, d, d, kernel))
                for u in [d+10, 410, 554]:
                    ref = [oracle(left, right, u, 19, d, g, kernel == "solid")
                           for g in [0, -.5, .5, -1, 1]]
                    self.assertAlmostEqual(cost[5, u], min(ref), delta=5e-8)
                    self.assertAlmostEqual(ref[b.SLOPES2.index(angle[5, u])],
                                           min(ref), delta=5e-8)

    def test_same_marginals_do_not_identify_depth_variance(self):
        # q=(δu,δv,d δZ/Z)。同一眼内的椭圆相同，跨眼项不相同。
        j = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 1, 0]])
        first = np.diag([4, 1, 1])
        second = np.array([[4, 0, -1.5], [0, 1, 0], [-1.5, 0, 4]])
        self.assertGreater(np.linalg.eigvalsh(second).min(), 0)
        a, c = (j @ m @ j.T for m in (first, second))
        assert_array_equal(a[:2, :2], c[:2, :2])
        assert_array_equal(a[2:, 2:], c[2:, 2:])
        self.assertEqual((a[0, 2], c[0, 2]), (4, 2.5))

    def test_equivalent_filter(self):
        # 只有在按斜率取最小之前，三点视差卷积才是体积分的等价解释。
        (left, right, _, _), _ = synthetic(1)
        separable = []
        for d in (64, 140, 367):
            sheet = np.array([
                [oracle(left, right, 420, 25, d+i, g, False)
                 for g in (-1, -.5, 0, .5, 1)] for i in (-1, 0, 1)])
            volume = [oracle(left, right, 420, 25, d, g, True)
                      for g in (-1, -.5, 0, .5, 1)]
            weights = np.array([1, 4, 1])/6
            assert_allclose(volume, weights @ sheet, atol=1e-14, rtol=0)
            separable.append(min(volume) - weights @ sheet.min(axis=1))
        self.assertGreater(max(separable), 1e-6)

    def test_streaming(self):
        rng = np.random.default_rng(329)
        cost = rng.integers(0, 8, (304, 13, 19)).astype("f")
        cost[rng.random(cost.shape) < .7] = np.inf
        cost[:, 0] = np.inf
        cost[5, 0, 1] = 0
        comp = b.Competition(cost.shape[1:])
        for d, values in enumerate(cost, 64):
            comp.update(d, values)
        winner = cost.argmin(axis=0) + 64
        winner[~np.isfinite(cost.min(axis=0))] = 0
        other = np.abs(np.arange(64, 368)[:, None, None]-winner) >= 4
        assert_array_equal(comp.disp, winner)
        assert_array_equal(comp.best, cost.min(axis=0))
        assert_array_equal(comp.alt, np.where(other, cost, np.inf).min(axis=0))
        assert_array_equal(comp.count, np.isfinite(cost).sum(axis=0))
        self.assertTrue((comp.gap()[0] == 0).all())

    def test_shift_and_rotation(self):
        for slope in (-1, 0, 1):
            pair, ds = synthetic(slope)
            field, p, info = b.initialize(pair)
            inside = p["u"] >= 377
            accepted = inside & p["keep"]
            true_d = ds[p["v"]]
            self.assertGreaterEqual(accepted.sum(), .5 * inside.sum())
            self.assertGreaterEqual((np.abs(p["d"]-true_d)[accepted] <= 1).mean(), .95)
            self.assertGreaterEqual((p["slope2"][accepted] == slope*2).mean(), .95)
            self.assertEqual(info["accepted"], len(field["xyz"]))
            self.assertFalse(p["keep"][p["u"] < 74].any())
            dst = BytesIO()
            np.savez(dst, **field)
            dst.seek(0)
            with np.load(dst, allow_pickle=False) as z:
                verify_field(z, pair, p)
        # 手算的 +45° 主动旋转和 180° 分支。
        matrices = np.array([[[5, 4, 0], [4, 5, 0], [0, 0, 4]],
                             np.diag([1, 3, 2]), np.diag([2, 1, 3])], float) * 1e-6
        scale, quat = b.axes(matrices)
        r = rotations(quat)
        assert_allclose((r * scale[:, None, :]**2) @ r.transpose(0, 2, 1),
                        matrices, rtol=0, atol=1e-18)

    def test_no_information(self):
        y, x = np.mgrid[:29, :480]
        mask = np.ones_like(y, bool)
        for img in (np.full_like(y, .5, dtype="f"), (y/30).astype("f"),
                    (.5 + .25*np.cos((x%16)*np.pi/8)).astype("f")):
            _, p, _ = b.initialize((img, img, mask, mask))
            self.assertFalse(p["keep"][p["u"] >= 377].any())
        _, _, info = b.initialize((img, img, mask, ~mask))
        self.assertEqual(info["no_support"], info["anchors"])

    def test_mask(self):
        (left, right, ml, mr), _ = synthetic()
        ml[19, 410] = mr[22, 300] = False
        p0 = b.initialize((left*ml, right*mr, ml, mr))[1]
        p1 = b.initialize((np.where(ml, left, 1), np.where(mr, right, 1), ml, mr))[1]
        for name in p0:
            assert_array_equal(p0[name], p1[name])
        for u, v, d in zip(*(p0[k][p0["keep"]] for k in ("u", "v", "d"))):
            self.assertTrue(ml[v-4:v+5, u-5:u+6].all())
            self.assertTrue(mr[v-4:v+5, u-d-10:u-d+11].all())

    def test_right_eye_rivals(self):
        # 两个不同的左眼位置在同一右眼位置有完全相同支持。
        rng = np.random.default_rng(329)
        left, right = rng.random((2, 19, 430), dtype=np.float32)
        for u in (197, 245):
            left[:, u-10:u+11] = right[:, 75:96]
        mask = np.ones_like(left, bool)
        _, p, _ = b.initialize((left, right, mask, mask))
        for u in (197, 245):
            i = p["u"] == u
            assert_array_equal(p["d"][i], u-85)
            self.assertFalse(p["keep"][i].any())

    def test_neighbour_cannot_lend_confidence(self):
        src, dst = b.Competition((1, 240)), b.Competition((1, 240))
        src.disp[0, 200], src.best[0, 200], src.alt[0, 200] = 100, .030, .038
        dst.disp[0, 100], dst.best[0, 100], dst.alt[0, 100] = 101, .001, .010
        t = np.ones_like(src.best)
        p, info = b.select(src, dst, t, t)
        self.assertFalse(p["keep"].any())
        self.assertEqual(info["reverse_conflict"], 1)

    def test_adversarial_flip(self):
        results = flips()
        assert_allclose(results["sheet"], [150, 0, .0005], rtol=0, atol=2e-7)
        assert_allclose(results["solid"], [100, .002, .01/6 + .0008], rtol=0, atol=2e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
