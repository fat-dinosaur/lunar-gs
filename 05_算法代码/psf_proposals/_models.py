"""Fixed geometry tables for scalar, finite-window translation models."""
from functools import lru_cache
import math

import numpy as np

from . import METHODS

COUNT = 64
STEP = 1./COUNT
KNOTS = np.linspace(-.5, .5, COUNT+1)
SIGMA = .75
SPLIT = 11/96


def gaussian(x):
    return np.exp(-.5*(x/SIGMA)**2)


def cubic(x):
    u = abs(x)
    return np.where(u < 1., 2/3-u*u*(1-u/2), np.maximum(2.-u, 0.)**3/6)


def broad(x):
    return (1-2*SPLIT)*cubic(x)+SPLIT*(cubic(x-1)+cubic(x+1))


def normalize(mass):
    return mass/mass.sum(axis=-1, keepdims=True)


def integrated(n, kernel):
    """Box-average a normalized point splat, using no exterior data.

    Over each finite interval [b,b+1], tabulate the antiderivative at
    k/COUNT. The box at i+s starts at b=i-1, u=s+.5 and ends at b=i,u.
    b=-1,n-1 denote integration intervals, not extrapolated source indices.
    """
    dx = np.arange(-1, n)[:, None]-np.arange(n)
    u = np.arange(COUNT+1)*STEP
    a = math.sqrt(.6)
    samples = STEP*(np.arange(COUNT)[:, None]+.5+.5*np.array([-a, 0., a]))
    weights = np.array([5., 8., 5.])*(STEP/18)
    raw = kernel(dx+samples[:, :, None, None])
    faces = kernel(dx+u[:, None, None])

    def collect(values, edges):
        bins = np.einsum("tbij,b->tij", values, weights)
        accum = np.empty_like(edges)
        accum[0] = 0.
        np.cumsum(bins, axis=0, out=accum[1:])
        total = accum[-1, :-1]-accum[:, :-1]+accum[:, 1:]
        deriv = edges[:, 1:]-edges[:, :-1]
        return total, deriv

    before = collect(normalize(raw), normalize(faces))
    if kernel is broad:
        return before, None
    box, dbox = collect(raw, faces)
    den = box.sum(axis=2, keepdims=True)
    after = box/den
    return before, (after, (dbox-after*dbox.sum(axis=2, keepdims=True))/den)


def collocate(box):
    """One solve per fixed n and model, equivalent to fitting each observation."""
    B = box[0][COUNT//2]
    try:
        cond = float(np.linalg.cond(B))
        if not np.isfinite(cond) or cond > 1.e12:
            return None, cond
        transform = np.linalg.solve(B, np.eye(len(B)))
    except np.linalg.LinAlgError:
        return None, math.inf
    return (box[0]@transform, box[1]@transform), cond


def lagrange(n):
    centers = np.arange(1, n-1)
    start = np.clip(centers-3, 0, n-7)
    x = KNOTS[:, None]+(centers-start)
    W = np.zeros((COUNT+1, n-2, n))
    D = np.zeros_like(W)
    j = np.arange(n-2)
    for r in range(7):
        basis, db = np.ones_like(x), np.zeros_like(x)
        for k in range(7):
            if k != r:
                db = (db*(x-k)+basis)/(r-k)
                basis = basis*(x-k)/(r-k)
        W[:, j, start+r] = basis
        D[:, j, start+r] = db
    return W, D


def natural(n):
    """Linear map from n samples to a natural cubic spline and its derivative."""
    eye = np.eye(n)
    system = 4*np.eye(n-2)+np.eye(n-2, k=1)+np.eye(n-2, k=-1)
    M = np.zeros_like(eye)
    M[1:-1] = np.linalg.solve(system, 6*np.diff(eye, n=2, axis=0))
    left = np.arange(1, n-1)[None, :]-(KNOTS[:, None] < 0).astype(int)
    v = (KNOTS+(KNOTS < 0))[:, None, None]
    u = 1.-v
    W = u*eye[left]+v*eye[left+1]+((u**3-u)*M[left]+(v**3-v)*M[left+1])/6
    D = eye[left+1]-eye[left]+((1-3*u**2)*M[left]+(3*v**2-1)*M[left+1])/6
    return W, D


@lru_cache(maxsize=3)
def tables(n):
    """Cache fixed maps by length only. Never retain observations."""
    gs, mass = integrated(n, gaussian)
    bs, _ = integrated(n, broad)
    gfit, cg = collocate(gs)
    bfit, cb = collocate(bs)
    boxes = {"gs_box": gs, "bspline_box": bs, "gs_fit": gfit,
             "bspline_fit": bfit, "gs_mass": mass}
    cond = {"gs_fit": cg, "bspline_fit": cb}
    maps = {"lagrange6": lagrange(n), "spline": natural(n)}
    failed = set()
    for key, pair in boxes.items():
        if pair is None:
            failed.add(key)
            pair = (np.zeros_like(gs[0]), np.zeros_like(gs[1]))
        maps[key] = (pair[0][:, 1:-1], pair[1][:, 1:-1])
    W, D = [np.stack([maps[name][i] for name in METHODS[1:]]) for i in range(2)]
    m = n//2
    weights = (1.-(np.arange(1-m, m)/m)**2)**2
    weights /= weights.sum()
    for block in (W, D, weights):
        block.setflags(write=False)
    return W, D, weights, cond, frozenset(failed)
