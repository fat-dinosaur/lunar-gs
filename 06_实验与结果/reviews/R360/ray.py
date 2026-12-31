"""R360 追加核算。给定仿射坐标和理想遮挡面，检查四处亮度比。"""

from math import exp, isclose, sqrt
from statistics import NormalDist

normal = NormalDist()


def intensity(t, side, u, gain):
    # side=+1 表示 L=X，side=−1 表示 R=X−D。
    # D 与给定屏幕横坐标的协方差为 ±t/2，该屏幕坐标方差为 1。
    cov = side * t / 2
    mean = cov * u
    std = sqrt(t - cov**2)
    return gain * exp(-u**2 / 2) * (1 - normal.cdf(-mean / std))


def main():
    if not __debug__:
        raise RuntimeError("请勿关闭断言")
    for t in (1, 2):
        for side, gain in ((1, 1.0), (-1, 0.7)):
            left, right = (intensity(t, side, u, gain) for u in (-1, 1))
            p = right / (left + right)
            k = side * normal.inv_cdf(p)
            estimate = 4 * k**2 / (1 + k**2)
            assert k > 0 and abs(estimate - t) < 1e-12
            for u in (-2, -1, 0, 1, 2):
                # 用同一 k 的二维软门，不读取三维体密度。
                flat = gain * exp(-u**2 / 2) * normal.cdf(side * k * u)
                assert isclose(flat, intensity(t, side, u, gain), abs_tol=1e-12,
                               rel_tol=0)
            print(f"t={t}, side={side:+d}, p={p:.9f}, t_hat={estimate:.9f}")


if __name__ == "__main__":
    main()
