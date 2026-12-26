"""Integer E016 linear observables. Heights in 1/64 m. No files or random inputs."""
from itertools import product
from math import isqrt
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

N, S, B = 33, 64, 16
X, Y = np.meshgrid(np.arange(N,dtype=np.int64), np.arange(N,dtype=np.int64))
CENTERS = tuple(product(range(14,19), repeat=2))  # (x,y)
LEAVES = (4,8,12,20,24,28)
I = np.stack([np.flatnonzero((X-x)**2+(Y-y)**2 <= 4) for x,y in CENTERS])
O = np.stack([np.flatnonzero(np.isin(np.maximum(abs(X-x),abs(Y-y)),[13,14])) for x,y in CENTERS])
DEN = 13*216
assert I.shape == (25,13) and O.shape == (25,216)


def diff(a):
    return a[...,LEAVES] - a[...,[16]]


def disk(a):
    f = a.reshape(*a.shape[:-2],-1)
    return 216*f[...,I].sum(axis=-1) - 13*f[...,O].sum(axis=-1)


def check(ok, why):
    if not np.all(ok):
        raise ValueError(why)


def between(d, lo, hi):
    return (np.minimum(0,hi) <= d) & (d <= np.maximum(0,lo))


def row_envelopes(lo, hi, b=B):
    """Exact propagated coordinate bounds of integer fields; no vertical edges."""
    check(lo.dtype.kind == hi.dtype.kind == "i" and lo.shape == hi.shape, "integer grid")
    check(isinstance(b,int) and 0 <= b <= 10**9 and lo.ndim == 2, "slope")
    check((lo>=-10**9)&(hi<=10**9)&(lo<=hi), "bounds")
    a, z = lo.astype(np.int64), hi.astype(np.int64)
    for span, step in ((range(1,lo.shape[1]),1), (range(lo.shape[1]-2,-1,-1),-1)):
        for j in span:
            a[:,j] = np.maximum(a[:,j],a[:,j-step]-b)
            z[:,j] = np.minimum(z[:,j],z[:,j-step]+b)
    check(a <= z, "empty row-slope intersection")
    return a,z


def bounds(lo, hi, b=B):
    """All 25 exact extrema and full attaining terrain witnesses for a box + row slopes."""
    a,z = row_envelopes(lo,hi,b)
    check(a.shape == (N,N), "size")
    low = np.broadcast_to(z, (25,N,N)).copy()
    high = np.broadcast_to(a, (25,N,N)).copy()
    for k,idx in enumerate(I):
        for i in idx:
            y,x = divmod(int(i), N)
            cost = b*abs(np.arange(N,dtype=np.int64)-x)
            low[k,y] = np.minimum(low[k,y],a[y,x]+cost)
            high[k,y] = np.maximum(high[k,y],z[y,x]-cost)
    for w in (low,high):
        check((a <= w) & (w <= z), "witness box")
        check(abs(np.diff(w,axis=-1)) <= b, "witness slope")
    return np.diag(disk(low)),np.diag(disk(high)),low,high


def box_disk(a,z):
    def extreme(a,b):
        return 216*a.ravel()[I].sum(axis=1)-13*b.ravel()[O].sum(axis=1)
    return extreme(a,z),extreme(z,a)


def check_move(v, plane, a, z, lo=None, hi=None, b=B, cap=256):
    """All points, 198 differences via independent endpoints, slope, and all 25 means."""
    check(between(v,a,z), "point")
    check(between(diff(v),a[:,LEAVES]-z[:,[16]],z[:,LEAVES]-a[:,[16]]), "pair")
    check(abs(v+plane) <= cap, "cap")
    check(abs(np.diff(v+plane,axis=1)) <= b, "slope")
    if lo is not None or hi is not None:
        check(between(disk(v),lo,hi), "disk")


def radius(dx,dy,square):
    if square:
        return np.maximum(abs(dx),abs(dy))
    d = dx*dx+dy*dy
    return np.fromiter(map(isqrt,d.flat),dtype=np.int64).reshape(d.shape)
