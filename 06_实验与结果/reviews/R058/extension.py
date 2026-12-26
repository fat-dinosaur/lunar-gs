"""Cross-check the oblique, same-field small-translation extension on a full 5 by 5 grid."""
from math import pi, sin, sqrt
import numpy as np
from texture import metrics, optical, render, require


def check(t):
    q, a = 4*pi/5, .00018
    shifts = np.array([[t, 2*t], [-2*t, t]])
    src = []
    for s in (1, -1):
        k = np.array([q, s*q])
        target = (1+1j*(shifts[0]@np.sin(k)))*np.exp(-1j*(shifts@k))-1
        beta, gamma = np.linalg.solve(np.expm1(-2j*pi*shifts*[1., s]), target)
        for c, u, v in ((1-beta-gamma, q, s*q), (beta, q-2*pi, s*q), (gamma, q, s*(q-2*pi))):
            src.append((a*c/(optical(u)*optical(v)), u, v))
    budget = sum(abs(c) for c, _, _ in src)
    y, x = np.indices((5, 5))
    first = render(src, x, y)
    second, other = (render(src, x+dx, y+dy) for dx, dy in shifts)
    Y, Z = first[0], second[0]
    gx, gy = [(np.roll(Y, -1, j)-np.roll(Y, 1, j))/2 for j in (1, 0)]
    solution = np.linalg.lstsq(np.stack([gx.ravel(), gy.ravel()], axis=1), (Z-Y).ravel(),
                               rcond=None)[0]
    e1 = np.max(abs(Z-other[0]))
    e2 = np.max(abs(Z-Y-t*(gx+2*gy)))
    e3 = np.max(abs(solution-shifts[0]))
    low = min(metrics(frame, 5)["center"][0] for frame in (first, second))
    true = metrics(first, 5)["true"][0]
    require(low > .0001044 and budget < .48 and max(e1, e2, e3) < 1e-10)
    return {"t": t, "budget": budget, "same_field": float(e1), "linear": float(e2),
            "LS_error": float(e3), "center_floor": low, "continuous_Y": true}


def sweep(n, sign):
    # Independent dense partition, with a triangle bound on every numerator between nodes.
    q = (n-1)*pi/n
    r = pi/28 if n == 7 else 2*pi/5
    a = .00745 if n == 7 else .00355
    v = .0077*(sqrt(3)/2+abs(optical(3*q)/optical(3*q-2*pi))/6)/optical(q) if n == 7 else 0
    E = 1+.5j*sin(q)
    start = (.1 if n == 7 else .15) if sign < 0 else .05
    edges = np.linspace(start, .5, 8193)
    l, u = edges[:-1], edges[1:]
    middle = sign*(l+u)/2

    def term(w, tr):
        return (abs(E*np.exp(1j*w*middle)-1)+abs(w*E)*(u-l)/2)/optical(tr)

    cost = v+a*(term(2*pi-q, q)+term(-q, 2*pi-q))/(2*np.sin(pi*l)*optical(r))
    require(cost.max() < .497)
    return float(cost.max())


if __name__ == "__main__":
    import json

    print(json.dumps({"small_steps": [check(2.**(-j)) for j in (5, 7, 10, 14)],
                      "author_sweep": {f"{n}/{s}": sweep(n, s)
                                       for n in (7, 5) for s in (-1, 1)}}, indent=2))
