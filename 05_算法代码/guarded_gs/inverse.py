"""Enclose every pre-convolution box in integer codes. No padding convention."""
import numpy as np

N = 33
Q = 4096
S = 1 << 20


class Inconsistent(ValueError):
    """The measured codes cannot have arisen from the stated model."""


def _check(codes):
    if (not isinstance(codes, np.ndarray) or np.ma.isMaskedArray(codes)
            or codes.dtype.kind != "i" or codes.dtype.itemsize != 4):
        raise TypeError("codes must be an int32 ndarray")
    if codes.shape != (2, N, N):
        raise ValueError("expected codes with shape [2,33,33]")
    # Inspect before any additions, multiplications, or narrow conversions.
    if int(codes.min()) < -1 or int(codes.max()) > Q+1:
        raise ValueError("codes outside the physical range including one error code")
    return np.ascontiguousarray(codes, dtype=np.int64)


def _matrix():
    d = [1, 6]
    for _ in range(2, N+1):
        d.append(6*d[-1]-d[-2])
    adj = tuple(tuple((-1)**(i+j)*d[min(i, j)]*d[N-1-max(i, j)]
                      for j in range(N)) for i in range(N))
    for i in range(N):
        for j in range(N):
            v = 6*adj[i][j]
            if i:
                v += adj[i-1][j]
            if i+1 < N:
                v += adj[i+1][j]
            if v != d[-1]*int(i == j):
                raise ArithmeticError("invalid adjugate")
    return d[-1], adj


DET, ADJ = _matrix()


def _coefficients(row):
    noise = 8*sum(map(abs, row))
    left = -noise-Q*(max(row[0], 0)+max(row[-1], 0))
    right = noise-Q*(min(row[0], 0)+min(row[-1], 0))
    return tuple(8*x for x in row), left, right


COEFF = tuple(_coefficients(row) for row in ADJ)


def _linear_bounds(c):
    bounds = []
    # .tolist() gives Python ints. DET and intermediate products exceed int64.
    for codes in c.reshape(-1, N).tolist():
        for row, a, b in COEFF:
            value = sum(k*v for k, v in zip(row, codes))
            lower = max(0, ((value+a)*S)//DET)
            upper = min(Q*S, -((-(value+b)*S)//DET))
            if lower > upper:
                raise Inconsistent("empty inverse interval")
            bounds.append((lower, upper))
    pairs = np.asarray(bounds, dtype=np.int64).reshape(*c.shape, 2)
    return pairs[..., 0], pairs[..., 1]


def _tighten(c, coarse):
    lo, hi = _linear_bounds(c)
    lo, hi = np.maximum(lo, coarse[0]*S), np.minimum(hi, coarse[1]*S)
    left, right = (c-1)*(8*S), (c+1)*(8*S)
    if np.any(lo > hi):
        raise Inconsistent("coarse and inverse intervals disjoint")
    for _ in range(16):
        # Boundary slots are independent unknown boxes in [0,Q] at every step.
        lower = np.pad(lo, ((0, 0), (0, 0), (1, 1)), constant_values=0)
        upper = np.pad(hi, ((0, 0), (0, 0), (1, 1)), constant_values=Q*S)
        x = np.maximum(lo, (left-upper[..., :-2]-upper[..., 2:])//6)
        y = np.minimum(hi, -((-right+lower[..., :-2]+lower[..., 2:])//6))
        if np.any(x > y):
            raise Inconsistent("empty neighbor intersection")
        if np.array_equal(x, lo) and np.array_equal(y, hi):
            break
        lo, hi = x, y
    return lo//S, -((-hi)//S)


def box_bounds(codes):
    """Return (loose, tight) pairs of inclusive integer lower and upper images."""
    c = _check(codes)
    coarse = np.maximum(0, c-(Q//4+1)), np.minimum(Q, c+(Q//4+1))
    return coarse, _tighten(c, coarse)
