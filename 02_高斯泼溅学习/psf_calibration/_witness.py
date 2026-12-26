"""Independent checked projection tables for a common minimum variance and extra heat."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, isqrt

import numpy as np

Q, P, S, E = 32, 1 << 20, 1 << 29, 1 << 27
I = np.int64


def ceil(x):
    return -((-x.numerator)//x.denominator)


@lru_cache(maxsize=16)
def _kernel(var):
    """K, K' at nonnegative i/Q, including rigorous rounding allowance in _radius."""
    if not F(49, 100) <= var <= F(289, 400):
        raise ValueError("sigma outside [0.70, 0.85]")
    scale = 1 << 240
    a, b = var.numerator, var.denominator
    density0 = isqrt(10**15 * b * scale**2 // (2 * a * 3141592653589793))
    half = {}
    for i in range(8*Q+1):
        if i == 8*Q:
            area, g = scale//2, 0
        else:
            # Integer recurrence for exp(-x^2/(2 var)) and its integral from 0.
            term = total = area = scale
            numer, denom = -i*i*b, 2*a*Q*Q
            for j in range(1, 281):
                term = (term*numer)//(j*denom)
                total += term
                area += term//(2*j+1)
            area = (area*i*density0)//(Q*scale)
            g = (total*density0)//scale
        half[i] = (area, g)
        half[-i] = (-area, g)
    table = []
    for i in range(9*Q+1):
        r = half[min(i+Q//2, 8*Q)]
        l = half[min(i-Q//2, 8*Q)]
        table.append([((u-v)*S + scale//2)//scale for u, v in zip(r, l)])
    data = np.array(table, dtype=I).T.copy()
    if np.max(np.abs(data)) > S:
        raise ArithmeticError("kernel range")
    data.flags.writeable = False
    return data


def _sample(var, idx):
    k, dk = _kernel(var)
    r = np.minimum(9*Q, np.abs(idx))
    return k[r], np.sign(idx)*dk[r]


def _bank(n):
    rows = []
    for r in range(min(5, n)):
        weights = [comb(r, j)*(P >> r) for j in range(r+1)]
        for j in range(n-r):
            rows.append([0]*j + weights + [0]*(n-r-j-1))
    return np.array(rows, dtype=I)


def _inverse(gram):
    """Numerical suggestions only. No solver or residual tolerance is trusted."""
    n = len(gram)
    mat = np.column_stack((gram, np.eye(n)))
    for j in range(n):
        mat[j] /= mat[j, j]
        col = mat[:, j].copy()
        col[j] = 0.
        mat -= col[:, None]*mat[j]
    return mat[:, n:]


def _radius(b, a, ref, target):
    """Upper bound on half L1, units P*2^32. All operations checked as int64."""
    if np.any(a > 4*P) or np.any(a < -4*P) or np.any(a.sum(axis=1) != P):
        raise ArithmeticError("witness mass")
    na = np.abs(a).sum(axis=1)
    if na.max() > 4*P:
        raise ArithmeticError("witness norm")
    val = np.abs(b @ target[0] - a @ ref[0])
    der = np.abs(b @ target[1] - a @ ref[1])
    mass = (val + np.maximum(val, (der+3*Q-1)//(3*Q))).sum(axis=1)
    return (mass+15)//16 + 4096*(P+na)


@lru_cache(maxsize=6)
def tables(n, sharp_var, v0, v1):
    """A[k,j,row,:] and checked residuals for heat/time endpoints.

    Only two half-intervals in heat are needed, or one degenerate cell.
    The tables never use readings, gains or offsets.
    """
    if not 1 <= n <= 17 or v0 < 0 or v1 < v0:
        raise ValueError("window or heat range")
    b = _bank(n)
    if np.min(b) < 0 or (b.sum(axis=1) != P).any():
        raise ArithmeticError("projection weights")
    u = np.arange(-8*Q, (n+7)*Q+1, dtype=I)
    idx = np.arange(n, dtype=I)[:, None]*Q-u
    ref = _sample(sharp_var, idx)
    x = ref[0]/S
    inv = _inverse(np.einsum("ik,jk->ij", x, x))
    lookup = np.einsum("ij,jk->ik", inv, x)
    heat = [v0] if v0 == v1 else [v0, (v0+v1)/2, v1]
    aa = np.empty((len(heat), Q+1, len(b), n), dtype=I)
    rho = np.empty(aa.shape[:-1], dtype=I)
    for k, v in enumerate(heat):
        for j in range(Q//2+1):
            target = _sample(sharp_var+2*v, idx+j)
            fit = np.einsum("ik,jk->ij", target[0]/S, lookup)
            raw = np.einsum("bi,ij->bj", b, fit)
            raw += ((P-raw.sum(axis=1))/n)[:, None]
            if not np.isfinite(raw).all() or np.max(np.abs(raw)) > 8*P:
                raise ArithmeticError("unusable candidate")
            a = np.rint(raw).astype(I)
            a[np.arange(len(b)), np.argmax(a, axis=1)] += P-a.sum(axis=1)
            mask = np.abs(a).sum(axis=1) > 4*P
            a[mask] = b[mask]
            if j == 0 and v == 0:
                a = b.copy()
                r = np.zeros(len(b), dtype=I)
            else:
                r = _radius(b, a, ref, target)
            aa[k, Q//2+j], rho[k, Q//2+j] = a, r
            if j:
                # Reflection reverses both coordinates AND centers within each row family.
                start = 0
                for width in range(min(5, n)):
                    end = start+n-width
                    aa[k, Q//2-j, start:end] = a[start:end][::-1, ::-1]
                    rho[k, Q//2-j, start:end] = r[start:end][::-1]
                    start = end
    # Round up to observation units, before multiplying by a gain bound.
    rr = (rho + 32*P-1)//(32*P)
    tv = np.abs(np.diff(b, axis=1, prepend=0, append=0)).sum(axis=1)
    step = (v1-v0)/2
    # Upper bound on interpolation in time and additional heat. No product term.
    coef = (F(3, 5*Q*Q) + F(9, 4)*step**2)/8
    pad = np.array([ceil(E*coef*int(t)/P) for t in tv], dtype=I)
    err = rr + pad
    na = np.abs(aa).sum(axis=3)
    for item in (b, aa, na, err):
        item.flags.writeable = False
    return b, aa, na, err
