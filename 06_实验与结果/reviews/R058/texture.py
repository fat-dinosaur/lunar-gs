"""No author or upstream research modules. Re-render every integer crop from spatial quadrature."""
import numpy as np
from math import cos, sin, exp, sqrt, pi, erf, fsum
from functools import cache


def require(ok):
    if not ok:
        raise ArithmeticError("independent rendering failed")


nodes, weights = np.polynomial.legendre.leggauss(16)


@cache
def optical(w):
    # Integrate the real-space response over all whole cells of [-12,12].
    def h(x):
        return (erf((x+.5)/(.75*sqrt(2)))-erf((x-.5)/(.75*sqrt(2))))/2
    return fsum(wt*cos(w*x)*h(x) for cell in range(-12, 12) for t, wt in zip(nodes, weights)
                for x in [cell+(t+1)/2])/2


def sources(n, d, fixed=False):
    q = (n-1)*pi/n
    b = .0108 if fixed else .00745
    A = [(b, pi/28)] if n == 7 else [(.0018, 2*pi/5), (.00175, -2*pi/5)]
    E = 1+.5j*sin(q)
    freq = np.array([q, q-2*pi])
    if fixed:
        coef = np.linalg.solve([np.ones(2), np.sin(freq/4)], [1., 0.])
        E = coef @ np.cos(freq/4)
    else:
        coef = np.linalg.solve([np.ones(2), np.exp(1j*d*freq)], [1., E])
    src = [(weight*a/optical(float(u))/optical(r), u, r) for a, r in A
           for weight, u in zip(coef, freq)]
    cost = sum(abs(c) for c, _, _ in src)
    if n == 7:
        v = .0077/optical(q)
        src.append((v, 0., q))
        z = optical(3*q)/optical(3*q-2*pi)
        if fixed:
            cost += v
        else:
            src.extend([(-v/6, 0., 3*q), (v*z/6, 0., 3*q-2*pi)])
            cost += v*(sqrt(3)/2+abs(z)/6)
    return src, cost, E, A


def render(src, x, y):
    z = [0., 0., 0.]
    for c, u, v in src:
        item = c*optical(float(u))*optical(v)*np.exp(1j*(u*x+v*y))
        z[0] += item.real
        z[1] -= item.imag*u
        z[2] -= item.imag*v
    return [.5+z[0], z[1], z[2]]


def metrics(frames, n):
    work = {}
    val, gx, gy = frames
    fwd = [np.roll(val, -1, j)-val for j in (1, 0)]
    cen = [(np.roll(val, -1, j)-np.roll(val, 1, j))/2 for j in (1, 0)]
    mix = np.roll(fwd[0], -1, 0)-fwd[0]
    def crop_mean(v):
        return sum(np.roll(v, (j, i), (0, 1)) for i in range(n) for j in range(n))/(n*n)
    for name, (x, y) in zip(("center", "forward", "true"), [cen, fwd, (gx, gy)]):
        mat = np.stack([crop_mean(x*x), crop_mean(x*y), crop_mean(y*x), crop_mean(y*y)], axis=-1)
        eig = np.linalg.eigvalsh(mat.reshape(-1, 2, 2))
        work[name] = [float(np.sqrt(eig[:, 0].min())), float((eig[:, 1]/eig[:, 0]).max())]
    work["mixed"] = float(np.sqrt(crop_mean(mix**2)).min())
    return work


def original(n, d, fixed=False):
    q = (n-1)*pi/n
    src, cost, E, A = sources(n, d, fixed)
    y, x = np.indices((56 if n == 7 else 5, n))
    frames = [render(src, x+t, y) for t in (0, d)]
    ms = [metrics(vals, n) for vals in frames]
    Y, Z = [f[0] for f in frames]
    if n == 7:
        vertical = .0077*np.cos(q*y)
    else:
        vertical = 0
    errors = [np.max(np.abs(v-.5-vertical-sum(a*(e*np.exp(1j*(q*x+r*y))).real for a, r in A)))
              for v, e in zip((Y, Z), (1., E))]
    if not fixed:
        errors.append(np.max(np.abs(Z-Y-(np.roll(Y, -1, 1)-np.roll(Y, 1, 1))/4)))
    require(max(errors) < 1e-10)
    limits = {7: [(.002045, 1.67), (.01025, 1.08), (.01466, 1.355), .001151],
              5: [(.001042, 2.63), (.001598, 5.17), (.002230, 6.97), .003969]}[n]
    if fixed:
        limits = [(.00207, 2.48), (.01052, 1.96), (0., 413.), 0.]
    for f in ms:
        for key, (floor, cap) in zip(("center", "forward", "true"), limits[:3]):
            require(f[key][0] > floor and f[key][1] < cap)
        require(f["mixed"] > limits[3])
    return {"budget": cost, "worst_error": float(max(errors)), "frames": ms}


def translated():
    src = [sources(7, d)[0] for d in (-.5, .5)]
    y, x = np.indices((56, 7))
    x = x+.25
    y0, y1 = [render(signal, x, y)[0] for signal in src]
    z0 = render(src[0], x-.5, y)[0]
    return {"Y_disagreement": float(np.max(abs(y0-y1))),
            "flow_error": float(np.max(abs(z0-y0-(np.roll(y0, -1, 1)-np.roll(y0, 1, 1))/4)))}


if __name__ == "__main__":
    import json

    summary = {f"n{i} d={d}": original(i, d, abs(d) == .25)
               for i in (7, 5) for d in ((-.5, .5, -.25, .25) if i == 7 else (-.5, .5))}
    summary["move_f_by_quarter"] = translated()
    print(json.dumps(summary, indent=2))
