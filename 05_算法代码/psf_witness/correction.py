"""Uniform right-inverse certificate for zero error. Verification uses no BLAS."""
from fractions import Fraction as F
from math import factorial

from .proof import S, U, Q, X, _moments, require

V = 1 << 30


def bounds(m, piece, residual):
    """Return exact rational upper bounds and the available radiance slack."""
    cols = piece["right_inverse"]  # columns of the approximate inverse
    density = piece["density"]
    bins = 2*(m+4)*density
    n = 2*m+1
    require(type(cols) is list and len(cols) == 2*n and
            all(type(col) is list and len(col) == bins and
                all(type(k) is int and abs(k) < 1 << 62 for k in col) for col in cols),
            "bad inverse shape or representation")
    left, right = piece["left"], piece["right"]
    h = F(right-left, X)
    size = max(sum(map(abs, row)) for row in zip(*cols, strict=True))
    norm = F(size, V)
    peak = max(max(map(abs, b)) for b in piece["controls"])
    margin = F(U-peak, 2*U)
    q = F(0)
    for offset, center, order in ((0, 0, 0), (n, left+right, Q)):
        matrix = _moments(m, density, center, cols, order)
        for i, row in enumerate(matrix, offset):
            d = 0
            for k in range(order+1):
                # Combine across cells BEFORE taking absolute values.
                r = sum(abs(entry[k]-(S*V if not k and i == j else 0))
                        for j, entry in enumerate(row))
                d += F(r, S*V*factorial(k))*h**k
            q = max(q, d)
    q += norm*(F(8*bins, S)+h**5/2)
    require(q < 1, "uncertified inverse")
    needed = norm*residual/(1-q)
    require(needed <= margin, "insufficient radiance margin")
    return dict(inverse_norm=norm, contraction=q, uncorrected=residual,
                required=needed, available=margin)


def lift(a, b, guides, budget):
    """Heuristic, called only for radii below 2^-28. Check every accepted result."""
    import numpy as np
    from .search import matrices, propose
    from .proof import check_piece

    if not guides:
        return [], 0
    guide = max(guides, key=lambda item: item["right"]-item["left"])
    lo, hi = guide["left"], guide["right"]
    m, density = len(a)//2, guide["density"]
    used = 0
    for power in range(1, 7):
        if used >= budget:
            break
        shrink = (hi-lo-(hi-lo)//(1 << power)+1)//2
        x, y = lo+shrink, hi-shrink
        if x >= y:
            break
        try:
            used += 1
            piece, _ = propose(a, b, x, y, 3, density, margin=.015625)
            if piece is None:
                continue
            A = np.vstack((matrices(m, density, 0.)[0], matrices(m, density, (x+y)/X)[0]))
            R = np.linalg.pinv(A)
            if not np.isfinite(R).all() or np.max(abs(R))*V >= 1 << 62:
                continue
            piece["right_inverse"] = np.rint(R.T*V).astype(np.int64).tolist()
            check_piece(a, b, F(0), piece)
            return [piece], used
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
            continue
    return [], used
