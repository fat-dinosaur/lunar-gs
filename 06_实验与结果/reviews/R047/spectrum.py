"""R047 synthetic affine controls. Same prior, support and 21 moment rows."""
from itertools import product
from math import sqrt
from collections import Counter
from pathlib import Path
import sys
import numpy as np

CODE = Path(__file__).resolve().parents[3] / "05_算法代码"
sys.path.insert(0, str(CODE))
from quintic_splat import fit, reserve5, Rejected

A = 9/16
MODES = ("entropy5", "reserve5", "signed")
ORDERS = [(i, k-i) for k in range(6) for i in range(k+1)]
MU = np.array([1., 0., A, 0., 3*A*A, 0.])
OMEGA = np.pi * np.arange(1, 96) / 100


def lattice(h):
    a = h * np.arange(-18, 19)
    return np.stack(np.meshgrid(a, a), axis=-1)


def signed(P, dP, q, h):
    # Affine only. The moment constraints in centered material coordinates
    # follow by invertible row operations from the corrected screen moments.
    # Obtain the phase from projected neighbors, using no camera-side input.
    eps = 1.e-24
    z = (P-q + 1j*eps*dP)/h
    idx = np.nonzero((z.real**2).sum(-1) < 36.)
    y, x = np.array(P.shape[:2]) // 2
    B = np.array([z[y, x+1]-z[y, x], z[y+1, x]-z[y, x]])
    u, v = (z[idx] @ np.linalg.inv(B)).T
    D = np.stack([u**i * v**j for i,j in ORDERS], axis=1)
    b = np.array([MU[i] * MU[j] for i,j in ORDERS])
    s = np.sum(z[idx]**2, axis=1)
    prior = np.exp(-s/(2*A)) * (1 - s/36)**4
    prior /= prior.sum()
    beta = np.linalg.solve((D.T * prior) @ D, b)
    w = prior * (D @ beta)
    residual = D.T @ w - b
    assert max(abs(residual.real)) < 1.e-10 and h*max(abs(residual.imag))/eps < 1.e-8
    return idx, w.real, w.imag/eps


def solve(method, P, dP, q, h):
    if method == "signed":
        return signed(P, dP, q, h)
    k = (fit if method == "entropy5" else reserve5)(P, dP, q, h)
    return k.index, k.w, k.dw


def exact_six(p):
    return np.array([p**6+15*p**4*A+45*p*p*A*A+15*A**3,
                     6*(p**5+10*p**3*A+15*p*A*A)])


def measure():
    phases = tuple(np.arange(8)/8) + (sqrt(2)-1,)
    h = 1.
    g = lattice(h)
    ideal = np.exp(-.5*A*OMEGA**2)
    for alpha, method in product((1., .875, .75, .5), MODES):
        P = g*[alpha, 1.]
        dP = np.broadcast_to([-alpha, 0.], P.shape)
        rows, errors = [], Counter()
        for px,py in product(phases, (0., sqrt(3)-1)):
            q = np.array([alpha*px, py])
            try:
                idx, w, dw = solve(method, P, dP, q, h)
            except Rejected as e:
                errors[str(e)] += 1
                continue
            assert all(np.array_equal(a, b) for a, b in zip(
                idx, np.nonzero(((P-q)**2).sum(-1) < 36.), strict=True))
            u = g[idx][:, 0]
            B = np.exp(1j*np.outer(u-px, OMEGA))
            val = w @ B
            tangent = dw @ B
            deficit = tangent - 1j*OMEGA*ideal
            sixth = np.array([w @ u**6, dw @ u**6]) - exact_six(px)
            if alpha == .75 and px == .375 and py != 0.:
                print("sixth anchor", method, *[f"{a:.11g}" for a in sixth])
            i = np.argmax(abs(deficit))
            rows.append((max(abs(val - ideal)), abs(deficit[i]), np.sum(tangent.imag < 0),
                         sum(np.maximum(-w, 0.)), max(abs(sixth)), np.abs(dw).sum(),
                         px, py, OMEGA[i]/np.pi, max(abs(tangent))))
        assert len(rows) + sum(errors.values()) == 18
        if not rows:
            print("spectrum", alpha, method, "ok", 0, dict(errors))
            continue
        r = np.array(rows)
        worst = np.argmax(r[:,1])
        print("spectrum", alpha, method, "ok", len(rows), "max V,J",
              *[f"{v:.9g}" for v in r[:, :2].max(0)],
              "negative_J", int(r[:,2].sum()), "negative_mass", f"{r[:,3].max():.9g}",
              "max abs dw sum", f"{r[:,5].max():.9g}",
              "worst px py k/pi", *[f"{v:.7g}" for v in r[worst,6:9]], dict(errors))


def exact_pair(q, t, h, angle, area, amps):
    cosine, sine = np.cos(angle), np.sin(angle)
    omega = np.array([6., 2.])
    ku = omega / cosine
    a = amps * np.exp(-.5*A*h*h*(omega**2 + .8**2))
    if area:
        a *= np.sinc(.45*h*ku/np.pi)*np.sinc(.45*h*.8/np.pi)
    phase = np.outer(q[:, 0] + sine*t, ku)
    ky = np.cos(.8 * q[:,1])
    return np.array([.5 + ky*(np.cos(phase) @ a), -ky*(np.sin(phase) @ (a*ku*sine))])


def pair():
    h = .5
    angle = np.deg2rad(20.)
    c, s = np.cos(angle), np.sin(angle)
    g = lattice(h)
    u, v = g[..., 0], g[..., 1]
    P = g * [c, 1.]
    dP = np.broadcast_to([-s, 0.], P.shape)
    q = h*np.array(list(product([-.45, .45], [-1.35, -.45, .45, 1.35])))
    amps = np.array([.30, -.18])
    material = .5 + (.30*np.cos(6*u) - .18*np.cos(2*u))*np.cos(.8*v)
    z, w = np.polynomial.legendre.leggauss(3)
    for area in (False, True):
        offsets = [(.45*h*z[[i,j]], w[i]*w[j]/4) for i,j in product(range(3), repeat=2)]
        if not area:
            offsets = [(np.zeros(2), 1.)]
        ref, J = exact_pair(q, 0., h, angle, area, amps)
        observed = exact_pair(q, .01, h, angle, area, amps)[0]
        joint = sum(m*exact_pair(q+d, 0., h, angle, False, amps) for d,m in offsets)
        print("truth", area, "J0", f"{J[0]:.11g}", "GL J0", f"{joint[1,0]:.11g}")
        for method in MODES:
            result = np.zeros((2, len(q)))
            rejected = Counter()
            for i, px in enumerate(q):
                for d,m in offsets:
                    try:
                        idx, weights, dw = solve(method, P, dP, px+d, h)
                    except Rejected as exc:
                        rejected[str(exc)] += 1
                        continue
                    result[:,i] += m*(np.stack([weights, dw]) @ material[idx])
            if rejected:
                print(method, area, "rejected rays", dict(rejected))
                continue
            y, j = result
            step = j @ (observed-y)/(j@j)
            small = .0005*np.sign(step)
            loss = lambda t: np.mean((exact_pair(q, t, h, angle, area, amps)[0]-observed)**2)/2
            print("pair", area, method, "flips true GL", sum(J*j < 0), sum(joint[1]*j < 0),
                  "J0 step_mm bias_mm loss0/small", *[f"{t:.10g}" for t in
                   (j[0], 1000*step, 1000*j@(ref-y)/(j@j), loss(0.), loss(small))])


if __name__ == "__main__":
    measure()
    pair()
