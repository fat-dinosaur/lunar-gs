"""Ideal rectangular pixel on an opaque height field, in the same camera as ordered.scene."""
from functools import lru_cache
import math

import numpy as np


H = 30.
VIEWS = (.75, -.90)
TAU = (-.004, -.002, .002, .004)
CASES = {
    "main": ("y", .5, False, False),
    "aa": ("y", .5, True, False),
    "narrow": ("y", .25, False, False),
    "normalized": ("y", .5, False, True),
    "x": ("x", .5, False, False),
}


@lru_cache(maxsize=4)
def rule(n):
    return np.polynomial.legendre.leggauss(n)


def b(y):
    a = np.clip(y + .5, 0., 1.)
    return a*a*(3.-2.*a)


@lru_cache(maxsize=8192)
def integral(s, w, kind, delta, n=32):
    if abs(delta) > .01 or not 0 <= w <= .5 or kind not in ("x", "y"):
        raise ValueError("Outside the specified pixel and surface family")
    r = math.hypot(1., s)
    u, v, f = 1./r, s/r, H*(1.+s*s)
    nodes, weights = rule(n)
    p, q = .5*nodes[None, :], w*nodes[:, None]
    m = .37 + delta
    den = u*f-v*p
    k = q/den
    y = k*H
    for _ in range(12):
        y = k*(H-m*b(y))
    level = b(y)
    z = m*level
    residual = np.max(np.abs(y-k*(H-z)))
    if not (np.max(np.abs(y)) < .404 and residual <= 1e-12):
        raise ArithmeticError("Surface intersection out of range")
    deriv = 1.5-6.*y*y
    dz = level/(1.+m*k*deriv)
    if kind == "x":
        x = (p*r*H-(u*p+v*f)*z)/den
        c, dc = .5+.03*x, -.03*(u*p+v*f)*dz/den
    else:
        c, dc = .2+.7*level, -.7*deriv*k*dz
    wt = .25*weights[:, None]*weights[None, :]
    return float((wt*c).sum()), float((wt*dc).sum()), float(residual)


def physical_record(s, w, kind):
    p0, j, _ = integral(s, w, kind, 0.)
    fd = (integral(s, w, kind, .0001)[0]-integral(s, w, kind, -.0001)[0])/.0002
    err, residual = 0., 0.
    for t in (0., *TAU, -.0001, .0001):
        a, b0 = integral(s, w, kind, t), integral(s, w, kind, t, 16)
        err = max(err, abs(a[0]-b0[0]), abs(a[1]-b0[1]))
        residual = max(residual, a[2], b0[2])
    return dict(s=s, w=w, kind=kind, P=p0, dP=j, fd=fd, max16_32=err, surface=residual,
                ok=(err <= 1e-10 and abs(fd-j) <= 1e-8 and residual <= 1e-12))
