"""人工频率构造与反方校验。仅标准库，无文件、随机数或外部输入。"""
from cmath import exp
from math import hypot, pi, sin, sqrt

Q = 4 * pi / 5
A = 0.00018
U = (1, 2)
V = (-2, 1)
P = tuple((i, j) for i in range(5) for j in range(5))


def dot(k, x):
    return k[0] * x[0] + k[1] * x[1]


def shifted(x, t, d):
    return x[0] + t * d[0], x[1] + t * d[1]


def response(x):
    return exp(-9 * x * x / 32).real * sin(x / 2) / (x / 2)


def coefficients(t, spectral):
    """直接对三频的三条复观测作带主元消元，保留光学域系数。"""
    modes = []
    for s in (-1, 1):
        k = (Q, s * Q)
        frequencies = (k, (Q - 2 * pi, s * Q), (Q, s * (Q - 2 * pi)))
        e = exp(1j * t * dot(k, U)) if spectral else 1 + 1j * t * (1 + 2*s) * sin(Q)
        matrix = [[exp(1j * t * dot(w, d)) for w in frequencies] + [y]
                  for d, y in (((0, 0), 1), (U, e), (V, e))]
        for col in range(3):
            pivot = max(range(col, 3), key=lambda i: abs(matrix[i][col]))
            matrix[pivot], matrix[col] = matrix[col], matrix[pivot]
            unit = matrix[col][col]
            assert abs(unit) > t
            matrix[col] = [v / unit for v in matrix[col]]
            for i in range(3):
                if i != col:
                    scale = matrix[i][col]
                    matrix[i] = [v - scale * r for v, r in zip(matrix[i], matrix[col])]
        modes.extend((w, A * matrix[i][-1]) for i, w in enumerate(frequencies))
    return modes


def sample(modes, x):
    return 0.5 + sum((z * exp(1j * dot(k, x))).real for k, z in modes)


def gradient(modes, x):
    return tuple(sum((1j * k[i] * z * exp(1j * dot(k, x))).real
                     for k, z in modes) for i in range(2))


def difference(modes, x):
    return tuple((sample(modes, shifted(x, 1, d)) - sample(modes, shifted(x, -1, d))) / 2
                 for d in ((1, 0), (0, 1)))


def eigenvalues(rows):
    xx = sum(x*x for x, y in rows) / len(rows)
    xy = sum(x*y for x, y in rows) / len(rows)
    yy = sum(y*y for x, y in rows) / len(rows)
    large = (xx + yy + hypot(xx-yy, 2*xy)) / 2
    # Cauchy–Binet avoids subtracting two similar eigenvalues.
    det = sum((x*b-y*a)**2 for n, (x, y) in enumerate(rows)
              for a, b in rows[:n]) / len(rows)**2
    return det / large, large


def limit():
    total = 0
    for s in (-1, 1):
        c = (1 + 2*s) * sin(Q)
        b = (Q + c/5) / (2*pi)
        g = (Q - 3*s*c/5) / (2*pi)
        frequencies = ((Q, s*Q), (Q-2*pi, s*Q), (Q, s*(Q-2*pi)))
        h = sum(z * (dot(k, U)**2 - dot(k, V)**2)
                for k, z in zip(frequencies, (1-b-g, b, g)))
        assert 39 < abs(h) < 43
        total += h*h
    return A * sqrt(total/80)


def check(t, spectral):
    modes = coefficients(t, spectral)
    radiance = sum(abs(z / (response(k[0]) * response(k[1]))) for k, z in modes)
    assert radiance < (0.38 if spectral else 0.473)
    base = [((Q, s*Q), A) for s in (-1, 1)]
    target = [(k, z * exp(1j * t * dot(k, U))) for k, z in base]
    err = wrong = 0
    for x in P:
        y = sample(modes, x)
        z = sample(modes, shifted(x, t, V))
        fit = y + t * dot(difference(modes, x), U)
        err = max(err, abs(y-sample(base, x)), abs(z-sample(modes, shifted(x, t, U))))
        if spectral:
            err = max(err, abs(z-sample(target, x)), abs(y-sample(target, shifted(x, -t, U))))
            wrong = max(wrong, abs(z-fit))
        else:
            err = max(err, abs(z-fit))
            wrong = max(wrong, abs(z-sample(target, x)))
    assert err < 2e-15 and wrong > 1e-9*t
    for d in ((0, 0), U, V):
        lo, hi = eigenvalues([difference(modes, shifted(x, t, d)) for x in P])
        assert sqrt(lo) > 0.0001044 and hi / lo < 1.0031
    ratio = sqrt(eigenvalues([gradient(modes, x) for x in P])[0]) / t
    assert ratio < 2
    print(f"{'DFT' if spectral else 'LIN'} {t:.8f}  {radiance:.7f}  {err:.2e}"
          f"  {wrong:.2e}  {ratio:.10f}")
    return ratio


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需要启用断言")
    print("model t          budget     max_err   other    sqrt_lambda_true/t")
    for spectral in (False, True):
        for power in (5, 8, 11, 14):
            ratio = check(2**-power, spectral)
        if not spectral:
            assert abs(ratio / limit() - 1) < 1e-5
    print(f"LIN limit {limit():.12f}")
