"""R390 人工复核。纯有理数外包，不读写数据文件。"""

from fractions import Fraction as F


def recover(p, s, beta):
    """输入顺序 L+, L-, R+, R-。"""
    lp, lm, rp, rm = p
    outer, inner = (lp + rm) / 2, (lm + rp) / 2
    c = s / beta + beta / (2 * s)
    d = (outer - inner) / (2 * s * beta)
    k = ((1 - c) * outer + (1 + c) * inner) / 2
    j = (s - beta / 2) * (lp - rm) + (s + beta / 2) * (lm - rp)
    return d, k, j


def symmetric(k, d, s, beta):
    a = k + d * beta**2 / 2
    h = -beta * d / 2
    assert a > 0 and d * a > h**2 and a > s * abs(h)
    return tuple(a - 2 * h * q + d * q**2 for q in (s, -s, s - beta, -s - beta))


def sharpness():
    eps = F(1, 1000)
    for x in (F(1, 100), F(1, 2), F(1), F(100)):
        beta = F(2)
        s = beta * x
        k0, d0 = F(1000), F(1)
        p = symmetric(k0, d0, s, beta)
        assert recover(p, s, beta) == (d0, k0, 0)
        c = x + 1 / (2 * x)
        for sign in (-1, 1):
            k = k0 - sign * c * eps
            d = d0 + sign * eps / (s * beta)
            pp = symmetric(k, d, s, beta)
            assert recover(pp, s, beta) == (d, k, 0)
            delta = tuple(u - v for u, v in zip(pp, p))
            assert delta == tuple(sign * j * eps for j in (1, -1, -1, 1))
            k = k0 + sign * eps / (2 * x * (1 + x))
            d = d0 - 2 * (k - k0) / beta**2
            assert k + d * beta**2 / 2 == k0 + d0 * beta**2 / 2
            assert max(abs(u - v) for u, v in zip(symmetric(k, d, s, beta), p)) == eps


def exp_minus(t):
    """exp(-t) 的 17、16 阶泰勒下、上界。"""
    assert 0 <= t <= 2
    value = term = F(1)
    for n in range(1, 18):
        term *= -t / n
        value += term
    return value, value - term


def pixel(center, n=32):
    """半宽 1/4 的正方形，复合中点法，利用纵向偶对称。"""
    assert n % 2 == 0
    d = F(1, 16)
    scale = 2**64
    lower = upper = 0
    for j in range(n):
        x = center + F(2 * j + 1 - n, 4 * n)
        for i in range(n // 2):
            y = F(2 * i + 1, 4 * n)
            den = 1 + d * x * (1 + x) + d * (1 - d / 4) * y**2
            t = (x**2 + y**2) / (2 * den)
            low, high = exp_minus(t)
            lower += (low * scale).__floor__()
            upper += (high * scale).__ceil__()
    margin = F(10, 96 * n**2)
    return 2 * F(lower, scale * n**2) - margin, 2 * F(upper, scale * n**2) + margin


def point_power(low, high):
    """从 I 区间外包 1/(-2 log I)，用 atanh 正项展开。"""
    assert 0 < low <= high < 1

    def g(t):
        u = (1 - t) / (1 + t)
        m = 10
        partial = 4 * sum(u**j / j for j in range(1, 2 * m, 2))
        return partial, partial + 4 * u ** (2 * m + 1) / ((2 * m + 1) * (1 - u**2))

    return 1 / g(low)[1], 1 / g(high)[0]


def show(tag, interval):
    lo, hi = interval
    assert 0 <= lo <= hi < 2
    down, up = (lo * 10**6).__floor__(), (hi * 10**6).__ceil__()
    print(f"{tag} [{down // 10**6}.{down % 10**6:06d}, {up // 10**6}.{up % 10**6:06d}]")


def integral():
    outer, inner, center = pixel(1), pixel(-1), pixel(0)
    for pair, code in zip((outer, inner, center), (162, 153, 250)):
        assert (2*code-1 < 510*(pair[0]-F(3, 8192))
                and 510*(pair[1]+F(3, 8192)) < 2*code+1)
    for label, pair in (("outer", outer), ("inner", inner), ("center", center)):
        show(label, pair)
    for label, (c0, c1) in (("peak", (F(1), F(1))), ("center", center)):
        u = point_power(outer[0] / c1, outer[1] / c0)
        v = point_power(inner[0] / c1, inner[1] / c0)
        d = (u[0] - v[1]) / 2, (u[1] - v[0]) / 2
        k = (5 * v[0] - u[1]) / 4, (5 * v[1] - u[0]) / 4
        for name, val in (("U", u), ("V", v), ("D", d), ("K", k)):
            show(f"{label}.{name}", val)
        assert d[0] > 0 and k[0] > 0
        assert not k[0] <= F(31, 32) <= k[1]


if __name__ == "__main__":
    sharpness()
    integral()
