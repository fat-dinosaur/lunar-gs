"""R284 的精确几何判据。输入为整数或精确分数字符串组成的地址对，拒绝浮点数。"""

from fractions import Fraction as Q
from itertools import combinations
import json
import sys


def rational(x):
    if type(x) not in (int, str, Q):
        raise TypeError("坐标请用整数或精确分数字符串，如 1 或 \"2/5\"")
    return Q(x)


def cross(y, b, c):
    return (b[0] - y[0]) * (c[1] - y[1]) - (c[0] - y[0]) * (b[1] - y[1])


def directions(addresses):
    """返回 (A, B, C, Y, β, γ)，B、C 按坐标排序，β+γ=1。"""
    points = sorted({(rational(x), rational(y)) for x, y in addresses})
    if not points:
        raise ValueError("需要至少一个地址")
    if len(points) < 4:
        return
    for y in points:
        for b, c in combinations((p for p in points if p != y), 2):
            area = cross(y, b, c)
            if not area:
                continue
            area_sign = 1 if area > 0 else -1
            size = abs(area)
            candidate = None
            for p in points:
                if p in (y, b, c):
                    continue
                # U,V,W 为同一面积分母下的重心分子。
                u = area_sign * cross(y, p, c)
                v = area_sign * cross(y, b, p)
                tail = size - u - v
                if min(u, v, tail) > 0 and tail * tail == 4 * u * v:
                    if candidate:
                        # 同一三角形和相同 Y 的不同候选会相互排除。
                        candidate = None
                        break
                    candidate = (p, (2 * u + tail) / (2 * size))
            if candidate is None:
                continue
            a, beta = candidate
            gamma = 1 - beta
            for z in points:
                if z == y:
                    continue
                u = cross(y, z, c) / area
                v = cross(y, b, z) / area
                # 把 h 正号和跨度式分别乘以 βγ 和 β²γ²。
                projection = gamma * u + beta * v
                first, second = gamma**2 * u, beta**2 * v
                if projection <= 0 or max(abs(first), abs(second), abs(first - second)) > projection**2:
                    break
            else:
                yield a, b, c, y, beta, gamma


def classify(addresses):
    """只对超线性给出精确阶。其余输出 O(kappa)，不自动声称有线性下界。"""
    best = None
    for d in directions(addresses):
        best = d
        if d[-2] != d[-1]:
            break
    if best is None:
        return {"order": "O(kappa)", "witness": None}
    beta, gamma = best[-2:]
    record = {key: list(map(str, p)) for key, p in zip("ABCY", best[:4])}
    record.update(beta=str(beta), gamma=str(gamma))
    return {
        "order": "Theta(kappa^(4/3))" if beta == gamma else "Theta(kappa^(3/2))",
        "witness": record,
    }


if __name__ == "__main__":
    print(json.dumps(classify(json.load(sys.stdin)), indent=2, ensure_ascii=False))
