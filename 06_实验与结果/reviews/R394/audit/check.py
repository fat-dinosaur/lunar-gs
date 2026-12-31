"""R394 人工单元核验。直接运行本文件。无需照片、场文件、标签或评分器。"""

from fractions import Fraction as F
from itertools import combinations
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "05_算法代码" / "ellipsoid_gs"))
import permit81 as m


COLORS = (0.0002, 0.9998)


def sub(u, v):
    return tuple(i - j for i, j in zip(u, v, strict=True))


def dot(u, v):
    return sum(i * j for i, j in zip(u, v, strict=True))


def best_gain(r, x, b, parts):
    """直接投影到预测增量的凸包，以二进制输入的精确分数作运算。

    在每个区间内，(a, ac) 的四个角经线性映射得到四个像素向量。
    整个凸包维数至多二。枚举顶点、线段及三角形的内部垂足已经完备。
    降秩时线段和顶点仍覆盖整个凸包。各区间分开，绝不跨缺口连线。
    """
    r, x, b = [tuple(F(float(v)) for v in row) for row in (r, x, b)]
    candidates = []
    for part in parts:
        vertices = [
            tuple(i * F(a) * (F(c) - j) for i, j in zip(x, b, strict=True))
            for a in part for c in COLORS
        ]
        for p in vertices:
            d = sub(r, p)
            candidates.append(dot(d, d))
        for p, q in combinations(vertices, 2):
            u, d = sub(q, p), sub(r, p)
            g, h = dot(u, u), dot(u, d)
            if g > 0 and 0 < h < g:
                candidates.append(dot(d, d) - h * h / g)
        for p, q, s in combinations(vertices, 3):
            u, v, d = sub(q, p), sub(s, p), sub(r, p)
            g, j, k = dot(u, u), dot(u, v), dot(v, v)
            det = g * k - j * j
            if not det:
                continue
            h, t = dot(u, d), dot(v, d)
            a, b2 = (h * k - t * j) / det, (t * g - h * j) / det
            if a > 0 and b2 > 0 and a + b2 < 1:
                candidates.append(dot(d, d) - a * h - b2 * t)
    return float(dot(r, r) - min(candidates))


def roots(p, q, scale=1):
    return (scale * p * q, -scale * (p + q), scale)


class Artificial(unittest.TestCase):
    def test_intervals(self):
        # 已知因式的二进制有理数。期望值手列，另含一个无理端点。
        u, v, w, z = 1 / 8, 3 / 8, 5 / 8, 7 / 8
        gap = 2 ** -22
        cases = {
            "空约束": ([], [(0, 1)]),
            "零行": ([(0, 0, 0), (1, 0, 0)], [(0, 1)]),
            "负常数": ([(-1, 0, 0)], []),
            "线性单点": ([(-v, 1, 0), (v, -1, 0)], [(v, v)]),
            "恰在两端": ([roots(0, 1)], [(0, 0), (1, 1)]),
            "外部双根": ([roots(2, 2, -1)], []),
            "双根孤点": ([roots(w, w, -1)], [(w, w)]),
            "正双根": ([roots(v, v)], [(0, 1)]),
            "曲线交": ([roots(u, z, -1), roots(v, w)], [(u, v), (w, z)]),
            "孤点和两段": ([roots(u, v), roots(v, z)], [(0, u), (v, v), (z, 1)]),
            "两孤点": ([roots(v, w), roots(v, w, -1)], [(v, v), (w, w)]),
            "窄缺口": ([roots(v, v + gap)], [(0, v), (v + gap, 1)]),
            "正比例缩放": ([roots(u, w, 2 ** -50)], [(0, u), (w, 1)]),
            "无理端点": ([(0.5, 0, -1)], [(0, math.sqrt(0.5))]),
        }
        for name, (rows, expected) in cases.items():
            with self.subTest(case=name):
                coeff = np.asarray(rows, dtype=float).reshape(-1, 3)
                result = sorted(m.intervals(coeff, 0.0, 1.0))
                merged = []
                for lo, hi in result:
                    self.assertTrue(0 <= lo <= hi <= 1)
                    if merged and lo <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                    else:
                        merged.append((lo, hi))
                self.assertEqual(len(merged), len(expected), merged)
                for got, want in zip(merged, expected, strict=True):
                    np.testing.assert_allclose(got, want, atol=2e-12, rtol=0)

    def test_clipped_domain(self):
        rows = np.array([roots(0.25, 0.75)])
        got = sorted(m.intervals(rows, 0.125, 0.75))
        np.testing.assert_allclose(got, [(0.125, 0.25), (0.75, 0.75)], atol=2e-12, rtol=0)

    def test_fit(self):
        x = [1.0, 0.5, 0.75]
        b = [0.25, 0.5, 0.75]
        full = [(0.0, 0.95)]
        split = [(0.0, 0.25), (0.625, 0.875)]
        # 内点 a=.5, c=.625。切掉该解，再把它单独加回。
        r = [0.1875, 0.03125, -0.046875]
        cases = {
            "内部垂足": (r, x, b, full),
            "垂足落缺口": (r, x, b, split),
            "孤点胜出": (r, x, b, [split[0], (0.5, 0.5), split[1]]),
            "上限色": ([0.55, 0.23, 0.42], x, b, full),
            "下限色": ([-0.1, -0.2, -0.3], x, b, full),
            "远段": ([0.38, 0.1, -0.04], x, b, split),
            "仅零": (r, x, b, [(0.0, 0.0)]),
            "零覆盖": (r, [0, 0, 0], b, full),
            "零覆盖且禁零": (r, [0, 0, 0], b, [(0.125, 0.25), (0.625, 0.75)]),
            "同色背景": (r, x, [0.5] * 3, split),
            "强制负增益": ([0, 0, 0], x, b, [(0.25, 0.8)]),
            "非零但微弱": ([i * 2 ** -22 for i in r], [i * 2 ** -22 for i in x], b, split),
        }
        for name, (res, weight, bg, parts) in cases.items():
            with self.subTest(case=name):
                expected = best_gain(res, weight, bg, parts)
                args = [np.asarray(t, dtype=float) for t in (res, weight, bg)]
                a, c, gain = map(float, m.fit(*args, list(parts)))
                self.assertTrue(all(map(math.isfinite, (a, c, gain))))
                self.assertTrue(any(l - 2e-12 <= a <= h + 2e-12 for l, h in parts), a)
                self.assertTrue(COLORS[0] - 2e-12 <= c <= COLORS[1] + 2e-12, c)
                if not any(weight):
                    self.assertAlmostEqual(a, parts[0][0], delta=2e-12)
                d = [i * a * (c - j) for i, j in zip(weight, bg, strict=True)]
                actual = math.fsum(i * (2 * j - i) for i, j in zip(d, res, strict=True))
                tol = 2e-11 * max(dot(res, res), abs(expected), 1e-20)
                self.assertAlmostEqual(actual, expected, delta=tol)
                self.assertAlmostEqual(gain, actual, delta=tol)


if __name__ == "__main__":
    unittest.main(verbosity=2)
