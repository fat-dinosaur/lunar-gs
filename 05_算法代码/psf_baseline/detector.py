"""Quadrature of the symmetric detector distribution, in units of h."""
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_legendre

ORDER = 32
TAIL = 1.e-19


def _rule(area, order):
    # A positive reference measure for the sum of independent offsets.
    # Symmetry gives zero diagonal for the Jacobi matrix.
    x, mass = roots_legendre(128)
    x *= 6.
    mass *= np.exp(-.5 * (x / .75)**2)
    if area:
        box, weight = roots_legendre(48)
        x = (x[:, None] + .45 * box).ravel()
        mass = np.outer(mass, weight).ravel()
    mass /= mass.sum()
    prev = 0.
    v = np.sqrt(mass)
    beta = []
    for _ in range(1, order):
        raw = x * v - prev
        b = np.linalg.norm(raw)
        beta.append(b)
        prev = b * v
        v = raw / b
    nodes, vec = eigh_tridiagonal(np.zeros(order), np.array(beta), lapack_driver="stev")
    # Restore reflection symmetry to floating-point accuracy.
    ww = vec[0]**2
    return (nodes - nodes[::-1]) * .5, (ww + ww[::-1]) * .5


@lru_cache(maxsize=12)
def detector(area, order=ORDER):
    """Offsets, normalized masses, and discarded pre-normalization mass."""
    nodes, weights = _rule(area, order)
    weights = weights / weights.sum()
    mass = np.outer(weights, weights)
    y, x = np.where(mass >= TAIL)
    xy = np.column_stack([nodes[x], nodes[y]])
    kept = mass[y, x]
    kept /= kept.sum()
    xy.setflags(write=False)
    kept.setflags(write=False)
    return xy, kept, float(mass[mass < TAIL].sum())
