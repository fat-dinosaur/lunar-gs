"""R363，水平仿射双目与对数线性辐射。标准库有理数核算。"""

from fractions import Fraction as F


def screen(rho, tilt, center=(0, 0)):
    # 归一化指数倾斜后协方差不变，均值平移 C @ tilt。
    a, b = tilt
    return ((center[0] + a + rho * b, 1), (center[1] + rho * a + b, 1))


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    lo, hi = F(1, 4), F(3, 4)
    for rho in (lo, hi, F(0)):
        slope = 1 - rho
        var = 2 - 2 * rho - slope**2
        assert var == 1 - rho**2 > 0
        assert screen(rho, (0, 0)) == ((0, 1), (0, 1))
        if rho:
            winner = min((lo, hi), key=lambda z: abs(slope - z))
            assert winner == (lo if rho == hi else hi)
        print(f"rho={rho}, slope={slope}, variance={var}")

    # 基底中心已知，辐射只依赖 U。
    known = F(1, 2), F(0)
    first = screen(lo, known)
    second = screen(hi, known)
    assert first == ((F(1, 2), 1), (F(1, 8), 1))
    assert second[1][0] - first[1][0] == F(1, 4)

    # 未知几何中心，或未知的二维辐射方向，均能复现目标。
    delta = (lo - hi) * known[0]
    assert screen(hi, known, (0, delta)) == first
    u, v = first[0][0], first[1][0]
    alternative = ((u - hi * v) / (1 - hi**2), (v - hi * u) / (1 - hi**2))
    assert alternative == (F(13, 14), F(-4, 7))
    assert screen(hi, alternative) == first
    print(f"identical marginals: right center shift {delta} or "
          f"tilt ({alternative[0]}, {alternative[1]})")


if __name__ == "__main__":
    main()
