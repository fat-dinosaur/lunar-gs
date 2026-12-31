"""Independent enumeration and counterexamples. No external inputs."""
from itertools import product
from pathlib import Path
import sys
from math import exp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"05_算法代码/ellipsoid_gs"))
from floor89 import bound, ordered


def ray(z, a):
    mass = value = 0.
    trans = 1.
    for t, u in sorted(zip(z, a)):
        value += trans*u*t
        mass += trans*u
        trans *= 1-u
    return value/mass


def brute():
    rng = np.random.default_rng(409)
    errors = []
    for n in range(1, 10):
        z = np.sort(rng.integers(1, 100, (n, 20))/10, axis=0)
        l = np.maximum(0., rng.random(z.shape)-.5)
        h = l+(1-l)*rng.random(z.shape)
        l[n//2] = h[n//2] = .96
        h[0, ::2] = 1
        lo, hi = ordered(z, l, h)
        for i in range(20):
            test = [ray(z[:, i], a) for a in product(*zip(l[:, i], h[:, i]))]
            errors += [abs(min(test)-lo[i]), abs(max(test)-hi[i])]
    assert max(errors) < 1e-12
    print("box tests", len(errors)//2, "max error", max(errors))


def reach():
    rng = np.random.default_rng(17)
    z = rng.uniform(.3, 20., (3, 7))
    y, x = np.indices(z.shape)
    for model in ("global", "unit", "registered"):
        lo, hi, cheap = bound(z, model, batch=8)
        assert (hi <= cheap+1e-12).all()
        for trial in range(12):
            A = rng.normal(size=z.shape+(2, 2))
            C = A @ A.swapaxes(-1, -2)
            if model == "unit":
                C /= np.linalg.eigvalsh(C)[..., -1, None, None]
            if model == "global":
                C *= 100
            if model == "registered":
                C *= (64/9-.3)/np.max(C.diagonal(axis1=-2, axis2=-1), axis=2)[..., None, None]
            inv = np.linalg.inv(C+.3*np.eye(2))
            uv = rng.uniform(-.999e-7, .999e-7, z.shape+(2,))
            for r, c in np.ndindex(z.shape):
                t = np.stack((x-c, y-r), axis=-1)+uv
                q = np.einsum("...i,...ij,...j->...", t, inv, t)
                a = np.where(q <= 9, .96*np.exp(-q/2), 0.)
                value = ray(z.ravel(), a.ravel())
                assert lo[r, c] <= value <= hi[r, c]
    print("SPD/edge/offset checks", 3*12*z.size)


def examples():
    c = .96*exp(-1/.6)
    for h in (.02, .1):
        z = np.array([[2, 2+h]])
        upper = bound(z)[1][0, 1]
        assert 0 < upper-(2+h-h*c/(.96+.04*c)) < 1e-6
        assert (upper < 2+h-.01) == (h == .1)
        print("two layers", h, "rear unavoidable mm", (2+h-upper)*1000)
    assert abs(ray([1.9, 2, 3.25], [.20, .96, .50])-2) < 1e-14
    z = np.array([[60., 70., 10.]])
    l, u, _ = bound(z)
    assert l[0, 0] < 60 < u[0, 0]
    assert .04*c*10 > .01 and -50*.96*exp(-4.5)+.04*.96*10 < -.01
    assert 9*(.125**2+.01) < 1
    checker = np.indices((4, 4)).sum(0) % 2*.05+2
    hi = bound(checker)[1]
    mae = np.maximum(0, checker-hi).mean()*1000
    assert mae > 11
    print("checker lower MAE mm", mae)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    brute()
    reach()
    examples()
