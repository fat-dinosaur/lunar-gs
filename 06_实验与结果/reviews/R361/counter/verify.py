"""人工反例的有理数核验。仅用 Python 标准库。"""

from fractions import Fraction as F


def transpose(a):
    return tuple(zip(*a))


def multiply(a, b):
    return tuple(tuple(sum(i * j for i, j in zip(x, y)) for y in transpose(b))
                 for x in a)


def push(j, s):
    return multiply(multiply(j, s), transpose(j))


def determinant(s):
    (a, b, c), (d, e, f), (g, h, i) = s
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def physical(x, height_sd, width_r, beta):
    """中心 (x,0,1)。输入协方差按 U,W,V 排列，输出为 (2f)^2 Sigma。"""
    s = ((1, beta, 0), (beta, width_r ** 2, 0), (0, 0, height_sd ** 2))
    inv = ((1 - x, 1 + x, 0), (0, 0, 2), (-1, 1, 0))
    body = push(inv, s)
    half = F(1, 2)
    proj = ((half, 0, -(1 + x) * half), (half, 0, (1 - x) * half), (0, half, 0))
    assert push(proj, body) == s
    assert determinant(body) == 16 * height_sd ** 2 * (width_r ** 2 - beta ** 2)
    assert height_sd > 0 and width_r >= abs(beta)
    return body


def same_axes():
    swap = ((0, 0, 1), (0, 1, 0), (1, 0, 0))
    for beta in (F(6, 5), F(2)):
        a, b = (physical(0, 2, 2, s * beta) for s in (1, -1))
        assert a == push(swap, b)
        assert a[0][0] > 0 and a[1][1] > 0
        assert (determinant(a) == 0) == (beta == 2)
        print("opposite slopes", beta, -beta, "det((2f)^2 Sigma)", determinant(a))


def screens(order):
    """返回左图原点的 w 和 dw/dU。透射顺序用正、负中心的下标表示。"""
    alpha = (F(3, 25), F(1, 25))
    assert F(3, 25) * F(11, 4) ** 2 < 1  # e < 11/4, opacity at the peak < 1
    da = (2 * alpha[0], -2 * alpha[1])
    if order is None:
        return alpha, da
    w, dw = [0, 0], [0, 0]
    t, dt = 1, 0
    for i in order:
        w[i], dw[i] = t * alpha[i], dt * alpha[i] + t * da[i]
        t, dt = t * (1 - alpha[i]), dt * (1 - alpha[i]) - t * da[i]
    assert sum(w) + t == 1 and sum(dw) + dt == 0
    return w, dw


def prediction(order, beta):
    w, dw = screens(order)
    m = tuple(center * (1 - b) for center, b in zip((2, -2), beta))
    value = sum(a * b for a, b in zip(w, m)) / sum(w)
    slope = sum(a * b + da * (z - value)
                for a, b, da, z in zip(w, beta, dw, m)) / sum(w)
    return value, slope


def depth_law(beta, height_scale=F(1)):
    law = []
    for i, b in enumerate(beta):
        x = F(1 if i == 0 else -1, 50)
        body = physical(x, (1 + 2 * i) * height_scale, 2, b)
        assert determinant(body) > 0
        if height_scale == F(1, 16):
            # 横深子块扣除纵轴特征值后仍正定，因此每核最短半轴已知。
            a, d = body[0][0] - body[1][1], body[2][2] - body[1][1]
            assert a > 0 and a * d > body[0][2] ** 2
        law.append((F(1, 2), 1, body[2][2]))
    return sorted(law)


def midpoint(beta):
    second, third = 0, 0
    for center, b in zip((2, -2), beta):
        s2 = (5 + 2 * b) / 4
        second += (center ** 2 + s2) / 2
        third += (center ** 3 + 3 * center * s2) / 2
    return second, third


def mixture():
    a = (F(9, 5), F(6, 5))
    b = a[::-1]
    assert midpoint(a) == (6, F(9, 10)) and midpoint(b) == (6, F(-9, 10))
    for height in (1, F(1, 16)):
        assert depth_law(a, height) == depth_law(b, height)
    print("depth law (weight, mean, scaled variance)", depth_law(a))
    for order in (None, (0, 1), (1, 0)):
        av, ad = prediction(order, a)
        bv, bd = prediction(order, b)
        assert av < 0 < bv and ad > 0 > bd and bv - av == F(6, 5)
        if order is None:
            assert (av, ad, bv, bd) == (F(-11, 10), F(3, 20), F(1, 10), F(-3, 20))
        print("order", order, "A", av, ad, "B", bv, bd)


def high_correlation():
    for n in (10, 100, 1000):
        rho = (1 - F(1, n), 1 - F(2, n))
        width_r = 3 / sum(rho)
        beta = tuple(width_r * r for r in rho)
        for i, s in enumerate(beta):
            assert determinant(physical(F((-1) ** i, 50), 1 + 2 * i, width_r, s)) > 0
        ad, bd = prediction(None, beta)[1], prediction(None, beta[::-1])[1]
        assert ad == -bd == (beta[0] - beta[1]) / 4 > 0
        print("high correlation n", n, "slopes", ad, bd)


if __name__ == "__main__":
    same_axes()
    mixture()
    high_correlation()
