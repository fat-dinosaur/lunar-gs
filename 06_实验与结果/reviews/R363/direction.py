"""R363 方向量、等光学厚度分裂和异深换序。无输入文件。"""

from fractions import Fraction as F
from itertools import product
from math import exp, log1p, prod


def direction():
    # 固定 p=a=Var(V)=1，故 p−q 是沿 (1,1) 的未归一度量。
    rho = F(199, 200)
    levels = (F(-1, 5), F(1, 5))
    rows = []
    for s, h in product(levels, repeat=2):
        row = [s, h]
        for gu, gv in ((h - s, s), (s, 0)):
            b = (1 - gu)**2 / rho**2
            q = 1 - gu - gv
            # 去公共纵向回归后，水平两变量行列式 b*(1−rho²)。
            assert b * (1 - rho**2) > 0 and 1 - gu > 0
            row.append(1 - q)
        assert row[2:] == [h, s]
        rows.append(row)
    vert, truth, good, bad = zip(*rows, strict=True)
    for predicted, target, corr in ((good, vert, 0), (bad, vert, 1),
                                    (good, truth, 1), (bad, truth, 0),
                                    ([2*x for x in good], truth, 1)):
        assert sum(predicted) == sum(target) == 0
        dot = sum(a*b for a, b in zip(predicted, target, strict=True))
        scale2 = sum(a*a for a in predicted) * sum(b*b for b in target)
        assert dot >= 0 and dot**2 == corr**2 * scale2 and scale2 > 0
    mae = sum(abs(a-b) for a, b in zip(bad, truth, strict=True)) / len(rows)
    assert mae == F(1, 5)
    print(f"vertical corr=(0,1), directional corr=(1,0), wrong MAE={mae}")


def midpoint(layers):
    mass = [-log1p(-a) for _, a, _ in layers]
    total = 1 - prod(1 - a for _, a, _ in layers)
    weights = []
    for i, (d, _, _) in enumerate(layers):
        exponent = sum(m / (1 + exp((d-dj) / 0.5))
                       for m, (dj, _, _) in zip(mass, layers, strict=True))
        weights.append(mass[i] * exp(-exponent))
    return total * sum(w * row[2] for w, row in zip(weights, layers, strict=True)) / sum(weights)


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    direction()
    for gap in (0, 5):
        other = (100, 3/4, 0)
        first = [(100 + gap, 15/16, 1), other]
        split = [(100 + gap, 3/4, 1)] * 2 + [other]
        y = midpoint(first)
        assert all(abs(midpoint(layers) - y) < 1e-12
                   for layers in (split, first[::-1], split[::-1]))
        if gap == 0:
            assert abs(y - 21/32) < 1e-12
        else:
            assert y < 15/16
        print(f"gap={gap}, revised light={y:.9f}")
    a, b = 0.9 * exp(-0.18), 0.8
    dz = 625.3173 * (1/(103 - 15*4/15) - 1/100)
    for weight, predicted in ((a, 49.96), ((1-b)*a, 9.99)):
        error = 1000 * weight * dz / (a+b-a*b)
        assert abs(error - predicted) < 0.01
        print(f"order error={error:.6f} mm")


if __name__ == "__main__":
    main()
