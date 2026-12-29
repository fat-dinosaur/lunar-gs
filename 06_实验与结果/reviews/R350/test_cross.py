"""R350 合成反证与旧实现一致性。只用内存数组。"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import unittest
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import birth3 as b
from test_birth import synthetic


def expanded(left, right, u, v, d, g2, kernel="solid", preblur=False):
    """直接按左右图下标求积。未调用快速实现的梯度、移位、卷积或投影。"""
    p, q, e = np.meshgrid(range(-4, 5), range(-4, 5, 2), [-1, 0, 1], indexing="ij")
    l, y = u+p, v+q
    r = l - d - (g2*q)//2 - e
    if np.min(r) < 1 or np.max(r) >= right.shape[1]-1:
        raise ValueError("右支撑缺失")
    # 输入样例已经在灰度域。先算原始左右导数，逐个比较右眼水平平移。
    def sample(img, x):
        return (img[y, x].astype(float),
                (img[y, x+1].astype(float)-img[y, x-1].astype(float))/2)
    il, dl = sample(left, l)
    ir, dr = sample(right, r)
    weights = np.array([1., 4., 1.])/6 if kernel == "solid" else np.array([0., 1., 0.])
    if preblur:
        ir = (ir @ weights)[..., None]
        dr = (dr @ weights)[..., None]
    loss = .5*np.minimum(abs(il-ir), .08) + np.minimum(abs(dl-dr), .06)
    px = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1])/25
    qy = np.array([1, 4, 6, 4, 1])/16
    return float(px @ (loss @ weights) @ qy)


def ordering():
    left = np.full((17, 430), .50)
    right = np.full_like(left, .516)
    # d=100 时横向交替，d=150 时常灰。g=0，比较同一整核的两种次序。
    u, v = 320, 7
    k = np.arange(-12, 13)
    right[:, u-100+k] = np.where(k%2, .46, .52)
    return {name: [expanded(left, right, u, v, d, 0, preblur=flag)
                   for d in (100, 150)]
            for name, flag in (("pairwise", False), ("preblur", True))}


def repeat_pair():
    # 左眼一块纹理在右图出现两次。错误副本的中心更像，外圈不连续。
    rng = np.random.default_rng(350)
    left = rng.uniform(.38, .62, size=(37, 430)).astype("f")
    right = np.zeros_like(left)
    u, v, d, false_d = 320, 19, 140, 80
    right[:, :-d] = left[:, d:]
    rows = slice(v-4, v+5)
    right[rows, u-false_d-6:u-false_d+7] = left[rows, u-6:u+7]
    right[rows, u-d-6:u-d+7] += .002
    ok = np.ones_like(left, bool)
    return (left, right, ok, ok.copy()), u, v


def repeat_results():
    pair, u, v = repeat_pair()
    table = {}
    for kernel in b.VARIANCE:
        unary, slopes, tl, tr = b.costs(pair, kernel)
        for mode in b.MODES:
            cost = b.paths.aggregate(unary) if mode == "paths" else unary
            p, _ = b.paths.decide(cost, slopes, tl, tr)
            i = (p["u"] == u) & (p["v"] == v)
            table[kernel+"_"+mode] = {
                "d": int(p["d"][i].item()), "kept": bool(p["keep"][i].item()),
                "at_80_140": cost[(v-4)//3, u, np.array([80, 140])-64].tolist(),
            }
    return table


class Cross(unittest.TestCase):
    def test_full_tap_equivalence(self):
        pair, _ = synthetic(1)
        l, r, ml, mr = pair
        dl = b.base.prepare(l, ml, 5)[0]
        dr = b.base.prepare(r, mr, 10)[0]
        for kernel in b.VARIANCE:
            for d in (64, 141, 367):
                planes = dict(b.horizontal(l, r, dl, dr, d-4, d+4, kernel))
                for g2 in b.base.SLOPES2:
                    scores = b.slanted(planes, d, g2, l.shape[0])
                    for u, v in [(d+10, 4), (430, 25), (554, 43)]:
                        a = expanded(l, r, u, v, d, g2, kernel)
                        self.assertAlmostEqual(a, scores[(v-4)//3, u], delta=1e-7)

    def test_old_curves_and_holes(self):
        pair, _ = synthetic(0)
        l, r, ml, mr = pair
        ml[17, 265] = mr[24, 330] = False
        dl, vl, _ = b.base.prepare(l, ml, 5)
        dr, vr, _ = b.base.prepare(r, mr, 10)
        for kernel in b.VARIANCE:
            unary, slopes, _, _ = b.costs(pair, kernel)
            for d, cost, angle in b.base.sweep(l, r, dl, dr, 64, 367, kernel):
                cost[:, :d] = np.inf
                cost[:, d:][~(vl[:, d:] & vr[:, :-d])] = np.inf
                assert_array_equal(unary[:, :, d-64], cost)
                assert_array_equal(slopes[:, :, d-64], angle)

    def test_equal_budget(self):
        pair, _ = synthetic()
        counts = []
        for kernel in b.VARIANCE:
            with (patch.object(b.cv2, "addWeighted", wraps=b.cv2.addWeighted) as af,
                  patch.object(b.cv2, "filter2D", wraps=b.cv2.filter2D) as xf):
                b.costs(pair, kernel)
                counts.append((af.call_count, xf.call_count))
        # 314 个原始平面，312 次三点散布，304×5 次两步竖向归约。
        self.assertEqual(counts, [(314+312+304*10, 314)]*2)

    def test_preblur_reverses_ranking(self):
        result = ordering()
        assert_allclose(result["pairwise"], [.01493333333333333, .008], atol=1e-12)
        assert_allclose(result["preblur"], [.0048, .008], atol=1e-12)

    def test_halo_and_slope_order(self):
        pair, _ = synthetic(1)
        l, r = pair[:2]
        w = np.array([1, 4, 1])/6
        gaps, edges = [], []
        for d in (64, 140, 367):
            z = np.array([[expanded(l, r, 420, 25, d+j, g2, "sheet")
                           for g2 in b.base.SLOPES2] for j in (-1, 0, 1)])
            a = [expanded(l, r, 420, 25, d, g2) for g2 in b.base.SLOPES2]
            assert_allclose(a, w @ z, atol=1e-14, rtol=0)
            gaps.append(min(a) - w @ z.min(axis=1))
            if d != 140:
                cut = w.copy()
                cut[0 if d == 64 else 2] = 0
                edges.append(np.max(abs(a-(cut/cut.sum()) @ z)))
        self.assertGreater(max(gaps), 1e-6)
        self.assertGreater(min(edges), 1e-6)

    def test_repeat(self):
        result = repeat_results()
        self.assertEqual(result["sheet_local"]["d"], 80)
        self.assertEqual(result["sheet_paths"]["d"], 140)
        self.assertTrue(result["sheet_local"]["kept"])
        self.assertTrue(result["sheet_paths"]["kept"])
        self.assertEqual(result["solid_local"]["d"], 80)
        self.assertEqual(result["solid_paths"]["d"], 140)

    def test_false_correction(self):
        # 两种物理解释可共享同一局部代价表，传播没有真值信息。
        c = np.full((3, 3, 9), np.inf, np.float32)
        c[:, :, 0], c[:, :, 8] = 0, .02
        c[1, 1, [0, 8]] = [.0036, 0]
        self.assertEqual(c[1, 1].argmin(), 8)
        self.assertEqual(b.paths.aggregate(c)[1, 1].argmin(), 0)

    def test_switches(self):
        pair, _ = synthetic()
        for kernel, mode in [("other", "paths"), ("solid", "other")]:
            with self.assertRaises(ValueError):
                b.initialize(pair, kernel, mode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
