"""R135. Exact traces from short periodic filters, plus independent Fourier audit.

No experimental inputs, no random simulation. From this folder run trace_check.py
in the project environment. --create only creates a new results file.
"""
import sys
import os
from pathlib import Path
import json
from fractions import Fraction as F
from math import isqrt
from functools import lru_cache

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

import numpy as np

N = 65
P = N*N
RAMP = list(range(-32, 33))
G = P*352
FILE = Path(__file__).with_name("traces.json")
S = F(13, 20)


def need(value, msg):
    if not value:
        raise ValueError(msg)


def convolve(a, b):
    c = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i+j] += x*y
    return c


def apply(h, x):
    return [sum(a*x[(k+i-len(h)//2) % N] for i, a in enumerate(h)) for k in range(N)]


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def norm(x):
    return dot(x, x)


def axis(h):
    """Squared norms of filtered one-dimensional linear forms."""
    one = [1]*N
    mean = sum(h)**2
    tilt = apply(h, RAMP)
    slope = F(norm(tilt), norm(RAMP))
    mass = norm(h)
    total = mass*N

    @lru_cache(None)
    def local(q):
        # 60 times the share, i*(sum of shares) minus weighted first moment.
        s = sum(q)
        t = sum(j*v for j, v in enumerate(q))
        u = [j*s-t for j in range(5)]
        p = [a*b for a, b in zip(q, u, strict=True)]
        return F(norm(convolve(h, q)), 60*s), F(norm(convolve(h, p)), 60*dot(p, u))

    level, gradient = F(0), F(0)
    for i in range(61):
        q = tuple(60//min(i+j+1, N-i-j, 5) for j in range(5))
        c, u = local(q)
        level += c
        gradient += u

    f = [1]*3
    d = [-1]*3+[0]+[1]*3
    disk = F(norm(convolve(h, f)), 9)
    diff = F(norm(convolve(h, d)), 9)
    curvature = norm(convolve(h, [1, -2, 1]))
    # Mean inner product of filtered disc differences with the filtered ramp.
    acc = 0
    for k in range(N-len(d)+1):
        row = [0]*k + d + [0]*(N-len(d)-k)
        acc += dot(apply(h, row), tilt)
    cross = F(acc, 3*59)
    need(norm(apply(h, one)) == mean*N and norm(RAMP)*N == G, "axis scale")
    return dict(m=mean, v=slope, A=total, h=mass, c=level, u=gradient,
                f=disk, d=diff, k=curvature, r=cross)


def traces(hy, hx, scale):
    y, x = axis(hy), axis(hx)

    def project(m, v):
        return scale*(y["A"]*x["A"] - y[m]*x[m] - y[v]*x[m] - y[m]*x[v])/P

    def edge(a, b):
        # The 4-cell separation means dot(disc diff, row ramp)=4.
        return scale*(a["d"]*b["f"] + b["m"]*(16*a["v"]-8*a["r"])/G)

    v, h = edge(y, x), edge(x, y)
    return dict(Q0=project("m", "v"), Q1=(v+h)/2, Q1_south=v, Q1_east=h,
                W=project("c", "u"), K=scale*y["h"]*x["k"])


def values():
    h = [1, 6, 16, 6, 1]
    b = convolve(h, h)
    need(norm(h) == 330 and norm(b) == 201670, "noise filters")
    a0 = traces(h, h, S*S/(330**2))
    a1 = traces(h, b, S*S*F(9, 4)/(330*201670))
    d = {name: a1[name]-a0[name] for name in a0}
    need(min(d["Q0"], d["Q1"], d["W"]) > 0 > d["K"], "trace signs")
    weight = d["W"]/(-d["K"])
    for a in (a0, a1):
        a["T"] = a["W"]+weight*a["K"]
    need(a0["T"] == a1["T"], "balance")
    return a0, a1, weight


def fourier():
    """Compute the diagonal of each form on unit Fourier modes, with no FFT of W."""
    k = np.arange(N)
    freq = 2*np.pi*k/N
    symbol = 16+12*np.cos(freq)+2*np.cos(2*freq)
    s0 = (.65*np.outer(symbol, symbol)/330.)**2
    ratio = 2.25*330/201670*symbol**2
    s1 = s0*ratio
    unit = np.exp(1j*np.outer(np.arange(N), freq))/np.sqrt(N)
    ramp = np.arange(N)-32
    c = unit.sum(axis=0)
    r = ramp@unit
    m, v = abs(c)**2/N, abs(r)**2/(ramp@ramp)
    q0 = (1-np.outer(m+v, m)-np.outer(m, v))/P

    # Marginal 3-cell means of each Fourier mode, differenced without wrapping.
    f = (unit[:-2]+unit[1:-1]+unit[2:])/3
    d = f[4:]-f[:-4]
    raw = np.outer(np.mean(abs(d)**2, axis=0), np.mean(abs(f)**2, axis=0))
    avg = np.outer(d.mean(axis=0), f.mean(axis=0))
    slope = 4*np.outer(r, c)/G
    vert = raw - 2*(avg*slope.conj()).real + abs(slope)**2
    horiz = vert.T
    curv = np.tile(np.mean(abs(np.diff(unit, n=2, axis=0))**2, axis=0)/N, (N, 1))

    # Weighted QR of each 5-point local plane basis, independent of rational formula.
    mass = 1/np.convolve(np.ones(61), np.ones(5))
    a = np.zeros(N)
    b = np.zeros(N)
    for i in range(61):
        root = np.sqrt(mass[i:i+5])[:, None]
        U = np.linalg.qr(root*np.column_stack((np.ones(5), np.arange(5))))[0]
        raw = abs(U.T@(root*unit[i:i+5]))**2
        a += raw[0]
        b += raw[1]
    w = (1-np.outer(a+b, a)-np.outer(a, b))/P
    targets = dict(Q0=q0, Q1=(vert+horiz)/2, Q1_south=vert, Q1_east=horiz, W=w, K=curv)
    return [{key: (diag*s).sum() for key, diag in targets.items()} for s in (s0, s1)]


def inertia():
    # Alternating series 2*atan(1/n) etc. Bracket pi and cos for k=14,15.
    def atan(n):
        x = sum(F((-1)**i, (2*i+1)*n**(2*i+1)) for i in range(16))
        return x, x+F(1, 33*n**33)

    def cosbounds(x):
        term = s = F(1)
        for j in range(1, 12):
            term *= -x*x/(2*j*(2*j-1))
            s += term
        return s, s-term*x*x/(24*23)

    a, b = atan(5), atan(239)
    pl, ph = 16*a[0]-4*b[1], 16*a[1]-4*b[0]
    need(3 < pl < ph < 4, "pi")
    out = {}
    for k in (14, 15):
        lo, hi = cosbounds(2*k*ph/N)[0], cosbounds(2*k*pl/N)[1]
        ratio = lambda x: F(9*330, 4*201670)*(14+12*x+4*x*x)**2
        q, r = ratio(lo), ratio(hi)
        need((q > 1 if k == 14 else r < 1) and r > q, "cut")
        out[str(k)] = [q*10**12//1, -((-r)*10**12//1)]
    return dict(ratio_x1e12=out, positive=(2*14+1)*N, negative=(N-29)*N, zero=0)


def pack(x):
    return dict(num=x.numerator, den=x.denominator, display=format(float(x), ".16g"))


def build():
    a, b, weight = values()
    z = fourier()
    err = max(abs(val-float(row[key])) for check, row in zip(z, (a, b), strict=True)
              for key, val in check.items())
    need(np.isfinite(err) and err < 1e-13, "independent Fourier mismatch")
    print("Fourier cross-check max |difference| m^2:", err)
    rows = {}
    for key in a:
        diff = b[key]-a[key]
        rows[key] = dict(C0=pack(a[key]), C1=pack(b[key]), D=pack(diff),
                         half_abs=pack(abs(diff)/2))
        print(key, *(f"{float(v):.15g}" for v in (a[key], b[key], diff/2)))
    delta = a["K"]-b["K"]
    curv2 = delta/F(3, 2)**4
    cut = isqrt((curv2*10**24)//1)
    need(F(cut, 10**12)**2 < curv2 < F(cut+1, 10**12)**2, "curvature")
    return dict(units="m^2", traces=rows, inertia=inertia(), T_weight=pack(weight),
                K_threshold=pack(delta), curvature_m_inv_x1e12=[cut, cut+1])


if __name__ == "__main__":
    data = build()
    if sys.argv[1:] == ["--create"]:
        with FILE.open("x", encoding="ascii", newline="\n") as f:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)
    else:
        need(not sys.argv[1:] and data == json.loads(FILE.read_bytes()), "archive mismatch")
        print("traces.json matched")
