"""R342 代价表反证、边界和初场接口回归，无实拍依赖。"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

from itertools import product
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import birth2 as b
from test_birth import synthetic, verify_field  # R329


def exhaustive_path(lines):
    """枚举所有前驱标签序列，不复用快速递推。仅用于短小的单条路径。"""
    labels = [np.flatnonzero(np.isfinite(row)) for row in lines]
    if not labels[-1].size:
        return np.zeros_like(lines[-1])
    start = 1 + max((i for i, domain in enumerate(labels) if not domain.size), default=-1)
    if start == len(lines)-1:
        return np.zeros_like(lines[-1])
    costs = np.full(len(lines[-1]), np.inf)
    for path in product(*labels[start:]):
        s = sum(float(lines[start+i, k]) for i, k in enumerate(path[:-1]))
        for before, after in zip(path, path[1:]):
            jump = abs(after-before)
            s += .0009*jump if jump <= 3 else .012
        costs[path[-1]] = min(costs[path[-1]], s)
    costs -= costs.min()
    costs[~np.isfinite(costs)] = 0
    return costs


def oracle(unary):
    result = unary.astype(float)
    for y, x in np.ndindex(unary.shape[:2]):
        a = exhaustive_path(unary[y, :x+1])
        z = exhaustive_path(unary[y, x:][::-1])
        c = exhaustive_path(unary[:y+1, x])
        d = exhaustive_path(unary[y:, x][::-1])
        result[y, x] += .5*(np.minimum(a, z)+np.minimum(c, d))
    return result


def rivals(a, z, width=3, height=3):
    # 两个相距 8 px 的候选，中间七个无效标签。
    c = np.full((height, width, 9), np.inf, np.float32)
    c[..., 0] = a
    c[..., 8] = z
    return c


class Paths(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(342)
        for shape in ((3, 4, 7), (4, 3, 5), (1, 4, 6), (4, 1, 4), (2, 2, 1)):
            c = rng.uniform(.0001, .03, shape).astype("f")
            c[rng.random(shape) < .3] = np.inf
            c[0, 1 if shape[1] > 1 else 0] = np.inf
            before = c.copy()
            with np.errstate(invalid="raise"):
                fast = b.aggregate(c)
            assert_array_equal(c, before)
            assert_array_equal(np.isfinite(fast), np.isfinite(c))
            assert_allclose(fast, oracle(c), atol=2e-8, rtol=0)

    def test_nonwinner_changes_decision(self):
        weak = rivals(.001, 0, height=1)
        weak[0, 1, [0, 8]] = [0, .002]
        strong = weak.copy()
        strong[0, [0, 2], 0] = .006
        assert_array_equal(weak.argmin(-1), strong.argmin(-1))
        a, z = [b.aggregate(c)[0, 1, [0, 8]] for c in (weak, strong)]
        assert_allclose(a, [.0005, .002], atol=1e-9)
        assert_allclose(z, [.003, .002], atol=1e-9)
        self.assertEqual((a.argmin(), z.argmin()), (0, 1))

    def test_correction_and_thin_object_loss(self):
        c = rivals(0, .02)
        c[1, 1, [0, 8]] = [.0036, 0]
        final = b.aggregate(c)[1, 1, [0, 8]]
        assert_allclose(final, [.0036, .012], atol=1e-9)
        self.assertEqual(c[1, 1].argmin(), 8)
        self.assertEqual(final.argmin(), 0)
        # 真值若为格点状细物体 8，同一观测就会从正确改到错误。
        self.assertNotEqual(final.argmin()*8, 8)

    def test_one_sided_and_break(self):
        c = rivals(0, 0, 7, 1)
        c[0, 0, 0] = .02
        c[0, 3, 8] = .002
        assert_array_equal(b.aggregate(c)[0, 3], c[0, 3])
        c[0, 6, 0] = .02
        self.assertEqual(b.aggregate(c)[0, 3].argmin(), 8)
        c[0, 2] = np.inf
        assert_array_equal(b.aggregate(c)[0, 3], c[0, 3])
        self.assertTrue(np.isinf(b.aggregate(c)[0, 2]).all())

    def test_ties_and_bounds(self):
        c = rivals(0, 0, 7, 6)
        assert_array_equal(b.aggregate(c), c)
        c[2, 2, [0, 8]] = [0, .0125]
        c[:, :2, 0] = c[:, 3:, 0] = .04
        c[:2, :, 0] = c[3:, :, 0] = .04
        self.assertEqual(b.aggregate(c)[2, 2].argmin(), 0)
        rng = np.random.default_rng(342)
        c = rng.uniform(0, .05, (8, 7, 11)).astype("f")
        e = b.aggregate(c)
        self.assertTrue(np.all((e >= c) & (e <= c + .01200001)))
        assert_allclose(e, b.aggregate(c[::-1])[::-1], atol=1e-8)
        assert_allclose(e, b.aggregate(c[:, ::-1])[:, ::-1], atol=1e-8)
        assert_allclose(e, b.aggregate(c[..., ::-1])[..., ::-1], atol=1e-8)

    def test_no_wrap_or_illegal_revival(self):
        one = np.array([[0, .05, .05, .05, .05, .05]], dtype="f")
        other = np.zeros_like(one)
        assert_allclose(b.message(one, other), [[0, .0009, .0018, .0027, .012, .012]],
                        atol=1e-9)
        other[0, 0] = np.inf
        assert_allclose(b.message(one, other), [[0, 0, .0009, .0018, .0111, .0111]],
                        atol=1e-9)
        with np.errstate(invalid="raise"):
            blank = np.full_like(one, np.inf)
            assert_array_equal(b.message(blank, other), np.zeros_like(one))
            assert_array_equal(b.message(one, blank), np.zeros_like(one))
            assert_array_equal(b.message(blank, blank), np.zeros_like(one))

    def test_local_replays_first_generation(self):
        pair, _ = synthetic(1)
        old, old_picks, _ = b.base.initialize(pair)
        local, picks, _ = b.initialize(pair, "local")
        for a, c in ((old, local), (old_picks, picks)):
            self.assertEqual(a.keys(), c.keys())
            for key in a:
                assert_array_equal(a[key], c[key])
        with self.assertRaises(ValueError):
            b.initialize(pair, "unknown")

    def test_full_field_and_mask(self):
        (l, r, ml, mr), ds = synthetic(-1)
        ml[10, 420] = mr[27, 270] = False
        pair = (l*ml, r*mr, ml, mr)
        field, p, counts = b.initialize(pair)
        verify_field(field, pair, p)
        self.assertEqual(counts["accepted"], len(field["xyz"]))
        q = b.initialize((np.where(ml, l, 1), np.where(mr, r, 1), ml, mr))[1]
        for key in p:
            assert_array_equal(p[key], q[key])
        interior = p["keep"] & (p["u"] >= 377)
        self.assertTrue(interior.any())
        assert_array_equal(p["d"][interior], ds[p["v"]][interior])


if __name__ == "__main__":
    unittest.main(verbosity=2)
