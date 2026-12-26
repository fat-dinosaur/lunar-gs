"""Independent two-frequency finite-window example. Python 3.12, standard library only."""

from math import cos, exp, floor, fsum, pi, sin, sqrt

VAR = 9 / 16
L, H, V = pi / 6, 2 * pi / 3, pi / 7
EPS = 0.01
SMALL = (-0.5, 0.5)
FULL = tuple(i - 5.5 for i in range(12))


def blur(w):
    return exp(-VAR * w * w / 2)


def response(w, n):
    """Odd derivative amplitude about the center of a 2n-tap Gaussian stencil."""
    d = [i + 0.5 for i in range(n)]
    b = [exp(-u * u / (2 * VAR)) for u in d]
    return fsum(u * sin(w * u) * z for u, z in zip(d, b)) / (VAR * fsum(b))


def exact(x, y, amp, n, surrogate=False):
    """Continuous Gaussian convolution, optionally with only two modified in-band gains."""
    def gain(w):
        return response(w, n) / w if surrogate else blur(w)

    scale = 0.15 * (1 + 0.1 * blur(V) * sin(V * y))
    lo, hi = scale * gain(L), scale * gain(H) * amp
    return (0.5 + hi * sin(H * x) - lo * sin(L * x),
            hi * H * cos(H * x) - lo * L * cos(L * x))


def discrete(x, y, amp, n):
    """Direct 2D summation and the quotient rule. The support is fixed locally."""
    sums = [[], [], [], []]
    for i in range(floor(x) - n + 1, floor(x) + n + 1):
        for j in range(y - n, y + n + 1):
            c = 0.5 + 0.15 * (1 + 0.1 * sin(V * j)) * (amp * sin(H * i) - sin(L * i))
            weight = exp(-((i - x) ** 2 + (j - y) ** 2) / (2 * VAR))
            deriv = weight * (i - x) / VAR
            for acc, value in zip(sums, (weight, deriv, weight * c, deriv * c)):
                acc.append(value)
    z, dz, b, db = map(fsum, sums)
    return b / z, (db - dz * (b / z)) / z


def in_band(x, y, amp, n):
    return exact(x, y, amp, n, True)


def compare(xs, amp, n, model, eps=EPS):
    coords = [(x, y) for y in range(4) for x in xs]
    obs = [exact(x + eps, y, amp, n)[0] for x, y in coords]
    ref = [exact(x, y, amp, n) for x, y in coords]
    fit = [model(x, y, amp, n) for x, y in coords]
    g = fsum((i - o) * j for (i, j), o in zip(ref, obs))
    gm = fsum((i - o) * k for (i, _), (_, k), o in zip(ref, fit, obs))
    gh = fsum((z - o) * k for (z, k), o in zip(fit, obs))
    dot = fsum(j * k for (_, j), (_, k) in zip(ref, fit))
    neg = sum(j * k < 0 for (_, j), (_, k) in zip(ref, fit))
    step = -gh / fsum(k * k for _, k in fit)
    refstep = -g / fsum(j * j for _, j in ref)

    def loss(t, renderer):
        return 0.5 * fsum((renderer(x + t, y, amp, n)[0] - o) ** 2
                          for (x, y), o in zip(coords, obs))

    delta = 1e-5
    for renderer, grad in [(exact, g), (model, gh)]:
        fd = (loss(delta, renderer) - loss(-delta, renderer)) / (2 * delta)
        assert abs(fd - grad) < 1e-10, (renderer.__name__, grad, fd)
    change = loss(step, exact) - loss(0, exact)
    print(f"{model.__name__:8} n={n:2} A={amp:.2f} points={len(coords):2} flip={neg:2} "
          f"dot={dot:+.9g} g={g:+.9g} mixed={gm:+.9g} model={gh:+.9g} "
          f"step={step:+.9g} refstep={refstep:+.9g} change={change:+.9g}")
    assert abs(gh - gm) < 1e-13
    return neg, dot, g, gh, change


def main():
    assert H * H + V * V < pi * pi
    a0 = L * blur(L) * cos(L / 2) / (H * blur(H) * cos(H / 2))
    for n in (4, 12):
        a1 = response(L, n) * cos(L / 2) / (response(H, n) * cos(H / 2))
        gains = [response(w, n) / (w * blur(w)) for w in (L, H)]
        bound = 2 * sqrt(gains[0] * gains[1]) / sum(gains)
        print(f"thresholds {a1:.10f}, {a0:.10f}, gains {gains}, rho_limit {bound:.10f}")
        assert 1.4 < a1 < 1.5 < a0 < 1.7
        for model in (discrete, in_band):
            neg, dot, g, gh, change = compare(SMALL, 1.5, n, model)
            assert neg == 8 and dot < 0 and g < 0 < gh and change > 0
            _, dot, g, gh, change = compare(FULL, 1.5, n, model)
            assert dot > 0 and g < 0 and gh < 0 and change < 0
        for amp in (1.4, 1.7):
            neg, dot, g, gh, _ = compare(SMALL, amp, n, discrete)
            assert neg == 0 and dot > 0 and g * gh > 0
    print("Checks passed.")


if __name__ == "__main__":
    main()
