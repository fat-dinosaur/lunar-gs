"""R363 交叉核算。全为内建合成常数，只用标准库。"""

from fractions import Fraction as F
from math import exp, isclose, sqrt


def conditional_texture(x, rho):
    # V | U=x 的高斯矩递推，含所有常数项。
    m = [F(1), rho * x]
    for n in range(2, 5):
        m.append(rho * x * m[-1] + (n - 1) * (1 - rho**2) * m[-2])
    return (x**4 + m[4] - F(5, 8) * x**2 * m[2] - F(33, 8) * (x**2 + m[2])
            + F(5, 4) * x * m[1] + 17)


def near(x, y):
    return isclose(x, y, abs_tol=1e-10, rel_tol=0)


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    # 两边都是至多四次的多项式，五点精确相等足以核实恒等式。
    for rho in (F(1, 4), F(3, 4)):
        for x in map(F, (-2, -1, 0, 1, 2)):
            expected = (247 * x**4 - 1102 * x**2 + 4037) / 256
            assert conditional_texture(x, rho) == expected
    assert 17 - F(19, 4)**2 / (4 * F(11, 32)) > 0
    print("conditional polynomial: exact match")

    # 左右横向条件方差相等，保序分支。
    a = b = 16
    tau = 0.05
    s = sqrt((b - tau**2) / a)
    gu = 1 - s
    marginal = a * gu**2 + tau**2
    assert near(marginal, 2 * a * gu) and not near(marginal, tau**2)
    assert near(s * s, 1 - tau**2 / b)
    print(f"g_u={gu:.12f} marginal={marginal:.12f} conditional={tau**2:.12f}")

    fb = 625.3173
    da, db = 103.0, 100.0
    wa, wb = 0.9 * exp(-0.5 * (15 / 25)**2), 0.8
    old_weights = wa, (1 - wa) * wb
    exchanged = (1 - wb) * wa, wb
    za, zb = fb / da, fb / db
    z_old = (old_weights[0] * za + old_weights[1] * zb) / sum(old_weights)
    gap_mm = (z_old - zb) * 1000
    assert abs(gap_mm + 144) < 1
    da_local = da - 15 * 0.2
    assert da_local == db
    for weights in (old_weights, exchanged):
        d = (weights[0] * da_local + weights[1] * db) / sum(weights)
        assert near(fb / d, zb)
    # A 灰度 1，B 灰度 0，黑背景。不归一的差只由 A 的贡献变化给出。
    delta = old_weights[0] - exchanged[0]
    assert near(delta, wa * wb)
    diff_mm = 1000 * ((za + zb) / 2 - 2 * fb / (da + db))
    assert diff_mm > 0
    print(f"axis error={gap_mm:.6f} mm; tie color jump={delta:.9f}; "
          f"mean conversion gap={diff_mm:.6f} mm")


if __name__ == "__main__":
    main()
