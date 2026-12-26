"""E021. Order-zero specialization of psf_motion_cone/_kernel.py at bc23e38.

The table, spatial Hermite bound and integer scales are inherited. Only integer
checks after proposal fitting enter the continuous-domain guarantee.
"""
from functools import lru_cache
from math import comb, isqrt

import numpy as np

Q = 32                 # spacing of both grids is 1/Q
P = 1 << 20            # projection coefficient scale
S = 1 << 29            # kernel scale
E = 1 << 32            # centered input scale
T = np.arange(-Q // 2, Q // 2 + 1, dtype=np.int64)
DTYPE = np.int64


@lru_cache(maxsize=1)
def _table():
    """K, K', K'' at nonnegative r/Q. Absolute error <= 2/S per entry (proof.md)."""
    f = 1 << 200
    c = isqrt((8 * 10**15 * f**2) // (9 * 3141592653589793))
    values = {}
    for r in range(8 * Q + 1):
        if r == 8 * Q:
            integral, density, deriv = f // 2, 0, 0
        else:
            # exp(-v), v=8 (r/Q)^2 /9. Integrate the same series on [0,r/Q].
            term = total = area = f
            for j in range(1, 241):
                term = (-term * 8 * r * r) // (9 * Q * Q * j)
                total += term
                area += term // (2 * j + 1)
            integral = (c * r * area) // (Q * f)
            density = (c * total) // f
            deriv = (-16 * r * density) // (9 * Q)
        values[r] = (integral, density, deriv)
        values[-r] = (-integral, density, -deriv)
    rows = []
    for j in range(9 * Q + 1):
        right = values[min(j + Q // 2, 8 * Q)]
        left = values[min(j - Q // 2, 8 * Q)]
        rows.append([((a - b) * S + f // 2) // f for a, b in zip(right, left)])
    data = np.array(rows, dtype=DTYPE).T.copy()
    if np.max(np.abs(data[:2])) > S or np.max(np.abs(data[2])) > 2 * S:
        raise ArithmeticError("kernel range")
    data.flags.writeable = False
    return data


def _samples(arg, order):
    tab = _table()
    val = tab[order, np.minimum(np.abs(arg), 9 * Q)]
    return val if order != 1 else np.sign(arg) * val


def _approx_inverse(gram):
    """Only proposes witnesses. No floating linear solve is trusted by the check."""
    n = len(gram)
    mat = np.column_stack((gram, np.eye(n)))
    for i in range(n):
        mat[i] /= mat[i, i]
        col = mat[:, i].copy()
        col[i] = 0
        mat -= col[:, None] * mat[i]
    return mat[:, n:]


@lru_cache(maxsize=8)
def _fit(n, order):
    """Least-squares guesses on the spatial grid for all translated basis vectors."""
    k = np.arange(n, dtype=DTYPE)
    u = np.arange(-8 * Q, (n + 7) * Q + 1, dtype=DTYPE)
    base = k[:, None] * Q - u
    x = _samples(base, 0) / S
    inverse = _approx_inverse(np.einsum("ik,jk->ij", x, x))
    fits = []
    for t in T:
        y = _samples(base + t, order) / S
        cross = np.einsum("ik,jk->ij", y, x)
        fits.append(np.einsum("ij,jk->ik", cross, inverse))
    return np.array(fits), base


def smooth_rows(n):
    """Seek directions whose derivative is reconstructible from the window."""
    fit, base = _fit(n, 1)
    residual = (_samples(base, 1) / S -
                np.einsum("ij,jk->ik", fit[Q // 2], _samples(base, 0) / S))
    gram = np.einsum("ik,jk->ij", residual, residual) / Q
    for penalty in (1e4, 1e6, 1e8):
        mat = _approx_inverse(np.eye(n) + penalty * gram)
        yield (mat / np.abs(mat).sum(axis=1, keepdims=True) * P).astype(DTYPE)


def _bank(n):
    # Nonnegative binomial averages and signed low-residual windows.
    rows = []
    for degree in range(5):
        mask = [comb(degree, j) * (P >> degree) for j in range(degree + 1)]
        for i in range(n - degree):
            rows.append([0] * i + mask + [0] * (n - degree - i - 1))
    return np.vstack((np.array(rows, dtype=DTYPE), *smooth_rows(n)))


@lru_cache(maxsize=2)
def witnesses(n):
    """Pair forward and reverse tests on the SAME d grid. Y and Z are centered.

    Returns y coefficients, z coefficients, radii, norms, row masses on z,
    and chord error coefficients. Reverse rows use the shifted field and -d.
    """
    if n not in (9, 17):
        raise ValueError("window length")
    bank = _bank(n)
    if bank.ndim != 2 or bank.dtype != DTYPE:
        raise ValueError("integer bank or derivative order")
    _, n = bank.shape
    if not (1 <= n <= 17) or np.any(bank < -P) or np.any(bank > P):
        raise ValueError("bank range")
    nb = np.abs(bank).sum(axis=1)
    if np.any(nb > P):
        raise ValueError("bank norm")
    fit, base = _fit(n, 0)
    guess = np.einsum("bi,tij->tbj", bank, fit)
    if not np.isfinite(guess).all() or np.max(np.abs(guess)) > 8 * P:
        raise ArithmeticError("bad suggestion")
    a = np.rint(guess).astype(DTYPE)
    a[np.abs(a).sum(axis=2) > 4 * P] = 0
    a[Q // 2] = bank
    na = np.abs(a).sum(axis=2)
    reference = [_samples(base, j) for j in (0, 1)]
    radii = []
    for i, t in enumerate(T):
        # R and its derivative w.r.t. -u, scaled by P*S.
        val = np.abs(bank @ _samples(base + t, 0) - a[i] @ reference[0])
        der = np.abs(bank @ _samples(base + t, 1) - a[i] @ reference[1])
        control = (der + 3 * Q - 1) // (3 * Q)
        mass = (val + np.maximum(val, control)).sum(axis=1)
        # E/(4*Q*S) = 1/16. The final allowance includes infinite tails.
        rho = (mass + 15) // 16 + 4096 * (na[i] + nb)
        if t == 0:
            rho[:] = 0
        radii.append(rho)
    tv = np.abs(np.diff(bank, axis=1, prepend=0, append=0)).sum(axis=1)
    factor = E // (2 * Q**2)
    curvature = tv * (9 * factor // 16)
    fixed = np.broadcast_to(bank, a.shape)
    # In both orders keep only positive target masses, so each test can
    # be turned into a strip for the same additive correction.
    left = np.concatenate((a, fixed), axis=1)
    right = np.concatenate((fixed, a[::-1]), axis=1)
    rho = np.stack(radii)
    rho = np.column_stack((rho, rho[::-1]))
    mass = right.sum(axis=2)
    keep = (mass.min(axis=0) >= P//4) & (rho.max(axis=0) <= 5*E*P)
    if not keep.any():
        raise ArithmeticError("empty bank")
    table = (left, right, rho, np.abs(left).sum(axis=2), np.abs(right).sum(axis=2), mass)
    values = tuple(np.ascontiguousarray(x[:, keep]) for x in table) + (np.tile(curvature, 2)[keep],)
    for x in values:
        x.flags.writeable = False
    return values
