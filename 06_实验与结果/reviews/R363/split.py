"""R363 软层序与凹坑反例。只核固定射线和解析函数，不训练。"""

from math import exp, expm1, log1p, prod


def normalized_order(layers, width=0.5):
    # 每层为视差、有效 alpha、标量灰度。
    total = 1 - prod(1 - a for _, a, _ in layers)
    scores = []
    for i, (d, a, _) in enumerate(layers):
        scores.append(a * prod(
            (1 - aj)**(1 / (1 + exp((d - dj) / width)))
            for j, (dj, aj, _) in enumerate(layers) if i != j
        ))
    return total, total * sum(q * item[2] for q, item in zip(
        scores, layers, strict=True)) / sum(scores)


def integrate(layers, width=0.5):
    # 均匀消光层，视差大为近。仅在常密度段上作解析积分。
    cuts = sorted({d + h for d, _, _ in layers for h in (-width, width)}, reverse=True)
    trans, light = 1.0, 0.0
    for near, far in zip(cuts, cuts[1:]):
        mid = (near + far) / 2
        active = [(-log1p(-a) / (2 * width), c) for d, a, c in layers
                  if abs(mid - d) < width]
        rate = sum(r for r, _ in active)
        if rate > 0:
            absorb = -expm1(-rate * (near - far))
            light += trans * absorb * sum(r * c for r, c in active) / rate
            trans *= 1 - absorb
    return 1 - trans, light


def main():
    if not __debug__:
        raise RuntimeError("核算要求启用断言")
    for gap in (0.0, 5.0):
        other = (100.0, 3 / 4, 0)
        first = [(100 + gap, 15 / 16, 1), other]
        split = [(100 + gap, 3 / 4, 1)] * 2 + [other]
        for fn in (normalized_order, integrate):
            a, i = fn(first)
            b, j = fn(split)
            assert abs(a - 63 / 64) < 1e-12 and abs(a - b) < 1e-12
            assert abs(fn(split[::-1])[1] - j) < 1e-12
            if fn is integrate:
                assert abs(i - j) < 1e-12
                assert abs(i - (21 / 32 if gap == 0 else 15 / 16)) < 1e-12
            elif gap == 0:
                assert abs(i - j - 3 / 64) < 1e-12
            print(f"gap={gap:.1f} {fn.__name__}: {i:.9f} -> {j:.9f}")

    r, fb, d0 = 15, 625.3173, 100
    d = d0 + 0.02 * r**2
    g = 0.04 * r
    tangent = d - r * g
    midpoint = d - r * g / 2
    errors = [1000 * (fb / v - fb / d0) for v in (d, tangent, midpoint)]
    assert 1 < abs(errors[1] / errors[0]) < 1.2 and abs(errors[2]) < 1e-12
    print("parabola center, tangent, Hermite (mm):", *(round(x, 6) for x in errors))
    for delta in (-2, 2):
        def curve(u):
            return d0 + 0.02 * u*u + delta * (1 - (u/r)**2)**2

        def slope(u):
            return 0.04 * u - 4 * delta * u / r**2 * (1 - (u/r)**2)

        assert curve(r) == curve(-r) == d and slope(r) == -slope(-r) == g
        assert curve(0) == d0 + delta
        # max |x*(1−x²)| on [−1,1] = 2/(3 sqrt(3)).
        assert g + 4 * abs(delta) / r * 2 / (3 * 3**0.5) < 1
        print(f"same endpoints and slopes, actual midpoint={curve(0)}")


if __name__ == "__main__":
    main()
