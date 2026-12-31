"""R360：连续仿射投影的解析核算。只用标准库，不读取外部数据。"""

import cmath
import math
from fractions import Fraction as F

X = (-1, 0, 1)
W = (F(1, 3),) * 3
H = F(1, 4)


def project(h, *, b=0, t=1, cross=(F(1, 2),) * 3):
    """返回左右横向的三个 (均值, 方差)。Y 独立、均值 0、方差 1。"""
    left, right = [], []
    for x, c in zip(X, cross, strict=True):
        assert t > c * c or t == c == 0
        d = b * x + h * (x * x - F(2, 3))
        left.append((F(x), F(1)))
        right.append((x - d, 1 + t - 2 * c))
    return left, right


def moments(parts, weights=W):
    """先求各分量相对混合均值的矩，再相加。正态矩由分部积分递推。"""
    assert sum(weights) == 1 and min(weights) > 0
    mu = sum(w * m for w, (m, _) in zip(weights, parts, strict=True))
    result = [mu, F(0), F(0), F(0), F(0)]
    for w, (m, v) in zip(weights, parts, strict=True):
        a, z = F(1), m - mu
        for n in range(2, 6):
            a, z = z, (m - mu) * z + (n - 1) * v * a
            result[n - 1] += w * z
    return tuple(result)


def phase(parts):
    """仅用于连续分布的特征函数，频率单位为弧度每像素。"""
    omega = math.pi / 2
    value = sum(cmath.exp(1j * omega * float(m) - omega**2 * float(v) / 2)
                for m, v in parts) / 3
    assert abs(value) > 1e-12
    return 3 * cmath.phase(value) / math.pi


def flat(delta=F(0)):
    """仿造目标前三阶矩。改变相关项，三轴坐标的边缘方差仍各为一。"""
    u, a = F(73, 72), F(143, 1728)
    var = (u + delta + a, u - 2 * delta, u + delta - a)
    cross = tuple(1 - v / 2 for v in var)
    return project(0, cross=cross)


def main():
    if not __debug__:
        raise RuntimeError("请勿关闭断言")
    for h in (-H, F(0), H):
        left, right = project(h)
        m, v, skew = moments(right)[:3]
        assert moments(left)[:3] == (0, F(5, 3), 0)
        assert (m, v) == (0, F(5, 3) + F(2, 9) * h**2)
        assert skew == -F(2, 3) * h + F(2, 27) * h**3
        assert abs(phase(right) - float(h)) < 1e-12
        for t in (0, 2):
            assert (left, right) == project(h, t=t, cross=(F(t, 2),) * 3)
        print(f"h={str(h):>4}  V={v}  M3={skew}  h_phase={phase(right):.9f}")

    for b in (F(0), F(1, 2), F(-1, 3)):
        assert moments(project(0, b=b)[1])[2] == 0
    target = moments(project(H)[1])
    assert flat()[0] == project(H)[0]
    replica = moments(flat()[1])
    assert target[:3] == replica[:3] and target[3] != replica[3]
    assert 0 < phase(flat()[1]) < float(H)
    print(f"flat  V={replica[1]}  M3={replica[2]}  h_phase={phase(flat()[1]):.9f}")
    print(f"flat M4 - target M4 = {replica[3] - target[3]}")

    # 独立复核者追加的代数反例。用有理数验证四阶差的系数和五阶零点。
    # 四阶至多二次，五阶至多二次，三点相同足以校验恒等式。
    k = F(62353, 1492992)
    for d in (F(-17, 96), F(-1, 50), F(0)):
        comp = moments(flat(d)[1])
        assert comp[:3] == target[:3]
        assert comp[3] - target[3] == k + 4 * d + 6 * d * d != 0
        assert comp[4] - target[4] == -F(143, 864) * 10 * (d + F(17, 96))
    assert k > 0 > k - F(4, 50) + F(6, 2500)

    weighted = moments(project(0)[1], (F(1, 2), F(1, 3), F(1, 6)))
    assert weighted[2] == F(7, 27)
    print(f"unequal weights, flat M3 = {weighted[2]}")
    cases = [project(h, b=F(11, 12)) for h in (H, -H)] + [project(0, b=F(5, 6))]
    assert all(l == cases[0][0] and sorted(r) == sorted(cases[0][1])
               for l, r in cases)
    for j, (_, r) in enumerate(cases):
        assert (r == sorted(r)) == (j == 2)
        print("right centers:", ", ".join(str(m) for m, _ in r))


if __name__ == "__main__":
    main()
