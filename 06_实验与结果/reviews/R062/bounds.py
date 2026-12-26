"""Independent arithmetic for R062. No imports from prediction or certification code."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import pairwise
from math import comb, isqrt
import numpy as np


D, H, S, CAP = 2048, 256, 2**30, 2**23
Q, E, P, R = 32, 2**32, 2**20, 2**29
W = 1 << 160


def need(ok, why):
    if not ok:
        raise ValueError(why)


def density(k):
    """exp(-8/9*(k/4096)^2). Each node from scratch, not a running product."""
    top, bot = k*k, 9*(1 << 33)
    u = W
    for j in range(16, 0, -1):
        u = W - (u*top)//(bot*j)
    for _ in range(12):
        u = u*u//W
    return u


def near(num, den):
    return (2*num+den)//(2*den)


def extend(arr, k):
    return (-1 if k < 0 else 1)*arr[min(abs(k), len(arr)-1)]


@lru_cache(maxsize=1)
def kernels():
    """Bracket the published rounding, and separately bound its continuous error."""
    f = [density(k) for k in range(16*D+1)]
    # Simpson and integrated cubic Hermite rules, with all common factors retained.
    sim, herm = [0], [0]
    # Hermite * 108 D^3 W = 54 D^2 (f_i + f_{i+1}) + 16 ((i+1)f_{i+1} - i f_i)
    for i in range(8*D):
        left, mid, right = f[2*i:2*i+3]
        sim.append(sim[-1]+left+4*mid+right)
        herm.append(herm[-1]+54*D**2*(left+right)+16*((i+1)*right-i*left))
    sd, hd = 2*sim[-1], 2*herm[-1]
    need(sd > 10*D*W and hd > 180*D**3*W, "normalization")
    gap, residual, half = sd, 0, []
    for k in range(8*D+D//2+1):
        l, r = k-D//2, k+D//2
        area = extend(sim, r)-extend(sim, l)
        cell = near(S*area, sd)
        gap = min(gap, sd-2*abs(S*area-cell*sd))
        diff = extend(herm, r)-extend(herm, l)
        residual = max(residual, abs(S*diff-cell*hd))
        half.append(cell)
    gap = F(gap, 2*sd*S)
    need(gap > F(17, 2**57), "production table rounding not pinned")
    # Density error < 2^-120. Hermite error per unit length <= 92/(720 D^4).
    upper = F(residual, hd*S)+17*(F(92, 720*D**4)+F(1, 2**116))+F(2, 2**56)
    need(upper < F(1, S), "insufficient quadrature pad")
    need(half[-1] == 0 and 0 <= min(half) <= max(half) <= S, "kernel support")
    tab = np.array(half[:0:-1]+half, dtype="<i8")
    # Maximum over every phase of a single nonnegative sampled translate.
    colsum = max(int(tab[i::8].sum()) for i in range(8))
    need(colsum <= S*H+8705 and CAP*colsum < 2**63, "int64 accumulator")
    # Coarser cone lattice. Build K and K' directly from high precision area/density.
    grid = []
    for k in range(9*Q+1):
        l, r = (k-Q//2)*(D//Q), (k+Q//2)*(D//Q)
        mass = extend(herm, r)-extend(herm, l)
        flux = f[min(2*abs(r), 16*D)]-f[min(2*abs(l), 16*D)]
        grid.append([near(R*mass, hd), near(R*flux*108*D**3, hd)])
    coarse = np.array(grid, dtype=np.int64).T
    need(np.max(abs(coarse)) <= R and not coarse[:, -1].any(), "cone kernel")
    tab.flags.writeable = coarse.flags.writeable = False
    # Integrated Gaussian CDF x Phi(x) + (9/16) G(x), in units 1/W.
    step = {}
    for j in range(-511, 512):
        k = j*(D//64)
        step[j] = near(W*(j*(hd//2+extend(herm, k))+36*f[2*abs(k)]*108*D**3), 64*hd)
    detail = dict(size=len(tab), sha256_le_i64=sha256(tab.tobytes()).hexdigest(),
                  min_rounding_gap=float(gap), absolute_error_bound=float(upper),
                  largest_translate_sum=colsum, positive_cap=CAP*colsum,
                  whole_domain_int64_headroom=(2**63-1)-CAP*colsum)
    return tab, coarse, detail, step


def dyadic(values, power):
    out = []
    for v in values:
        a, b = float(v).as_integer_ratio()
        need(power % b == 0, "non-dyadic at declared precision")
        out.append(a*(power//b))
    return out


@lru_cache(maxsize=2)
def translates(n):
    """Eight sub-phases. Coefficient row i explicitly samples K(u-i-phase/D)."""
    radius = n//2+9
    u = np.arange(-radius*H-H//2, radius*H+H//2+1)
    i = np.arange(n)-n//2
    arg = (u[None, :]-H*i[:, None])*8
    table = kernels()[0]
    end = len(table)//2
    # Shape [phase, row, u]. Invariant up to even symmetry of K.
    return np.stack([table[end+np.minimum(abs(arg-p), end)] for p in range(8)])


def supports(c, ticks):
    n = len(c)//2
    basis = translates(n)
    count = basis.shape[-1]-H
    a, b = np.array(c, dtype=np.int64).reshape(2, n)
    fixed = a @ basis[0, :, H//2:H//2+count]
    memo, values = {}, []
    for tick in ticks:
        whole, phase = divmod(tick, 8)
        if phase not in memo:
            memo[phase] = b @ basis[phase]
        start = H//2-whole
        field = fixed + memo[phase][start:start+count]
        need(field[0] == field[-1] == 0, "window endpoint")
        # sum [g]+ = (sum |g| + sum g)/2, convert both before adding.
        values.append((int(abs(field).sum())+int(field.sum()))//2)
    return values


def column(c, ticks, v, eps):
    need(type(c) is list and len(c) == len(v) and len(c) in (18, 34)
         and all(type(x) is int for x in c), "integer column")
    need(type(ticks) is list and 2 <= len(ticks) <= 512
         and all(type(t) is int and -1024 <= t <= 1024 for t in ticks)
         and all(l < r for l, r in pairwise(ticks)), "ticks")
    n = len(c)//2
    a, b = sum(map(abs, c[:n])), sum(map(abs, c[n:]))
    m = a+b
    need(0 < m <= CAP, "mass")
    need(all(type(x) is int for x in (*v, eps)) and eps >= 0, "observation scale")
    # v and eps are 2^48-scaled Python integers. All terms below in units 1/(m*2^56).
    data = sum(w*x for w, x in zip(c, v, strict=True)) - m*eps
    pad = (2*(n//2+9) << 26) + 1 + (9 << 35)
    room = (data << 8)*m - pad*m*m
    sums = supports(c, ticks)
    slack = []
    for j, (l, r) in enumerate(pairwise(ticks)):
        margin = room - (max(sums[j:j+2]) << 18)*m - (9 << 29)*a*b*(r-l)**2
        need(margin > 0, ("nonpositive strict separation", j, l, r, margin))
        slack.append(margin)
    return m, slack, sums


def hull(pieces):
    """Union on the continuous line. Adjacent closed segments may touch at one endpoint."""
    merged = []
    for l, r in sorted(pieces):
        need(-1024 <= l < r <= 1024, "cut limits")
        if not merged or merged[-1][1] < l:
            merged.append([l, r])
        else:
            merged[-1][1] = max(r, merged[-1][1])
    if merged == [[-1024, 1024]]:
        return "conflict", [-.5, .5]
    left = merged[0][1] if merged and merged[0][0] == -1024 else -1024
    right = merged[-1][0] if merged and merged[-1][1] == 1024 else 1024
    return ("unknown" if right-left == D else "bounded"), [left/D, right/D]


def roots(a, b, c, q, scaled):
    # Necessary a*x^2+b*x+c <= 0. Replicate outward square-root precision.
    need(a > 0, "positive curvature")
    mul = q if scaled else 1
    det = mul*mul*(b*b-4*a*c)
    if det < 0:
        return 1, 0
    ceil = 0 if not det else isqrt(det-1)+1
    span = ceil*(q//mul)
    return (-b*q-span)//(2*a), -((b*q-span)//(2*a))


def chord(v, e):
    n = len(v)//2
    scale, q = 2**48, 2**40
    # Normalize to the actual smallest common denominator of v, e and 7/16.
    factor = min(t & -t for t in [scale//16, e, *v] if t)
    a = 7*(scale//16)//factor
    spans = []
    for sign in (-1, 1):
        low, high = 0, q//2
        for j, step in ((0, sign), (n, -sign)):
            for i in range(n):
                if not 0 <= i+step < n:
                    continue
                x = v[j+i]
                for sense in (-1, 1):
                    b = sense*(x-v[j+i+step])//factor-a
                    c = (sense*(v[n-j+i]-x)-2*e)//factor
                    l, r = roots(a, b, c, q, True)
                    low, high = max(low, l), min(high, r)
        if low <= high:
            spans.extend([sign*low, sign*high])
    need(spans, "empty chord")
    return [min(spans)/q, max(spans)/q]


def basis(n, tick):
    u = np.arange(-8*Q, (n+7)*Q+1, dtype=np.int64)
    arg = Q*np.arange(n)[:, None]+tick-u
    values = kernels()[1][:, np.minimum(9*Q, abs(arg))]
    values[1] *= np.sign(arg)
    return values


@lru_cache(maxsize=2)
def bank(n):
    # Floating least squares only proposes signed integer rows. Bound every row anew.
    ref = basis(n, 0)
    x, dx = ref/R
    rows = []
    for length in range(1, 6):
        weights = [comb(length-1, k)*(P >> (length-1)) for k in range(length)]
        rows.extend(np.pad(weights, (i, n-length-i)) for i in range(n-length+1))
    gram = x @ x.T
    residual = dx-np.linalg.solve(gram, x@dx.T).T@x
    for lam in (1e4, 1e6, 1e8):
        guesses = np.linalg.inv(np.eye(n)+(lam/Q)*(residual@residual.T))
        rows.extend(np.trunc(P*guesses/abs(guesses).sum(axis=1, keepdims=True)).astype(np.int64))
    b = np.asarray(rows, dtype=np.int64)
    norm = abs(b).sum(axis=1)
    need(0 < min(norm) <= max(norm) <= P, "kernel row norms")
    tv = abs(np.diff(b, axis=1, prepend=0, append=0)).sum(axis=1)
    curve = tv*(9*E//(32*Q**2))
    all_a, all_rho, all_w = [], [], []
    for t in range(-16, 17):
        shifted = basis(n, t)
        proposal = np.linalg.solve(gram, x@(shifted[0]/R).T).T
        a = np.rint(b@proposal).astype(np.int64)
        a[abs(a).sum(axis=1) > 4*P] = 0
        if t == 0:
            a = b.copy()
        w = norm + abs(a).sum(axis=1)
        need(max(w) <= 5*P, "cone mass")
        f, g = abs(b @ shifted - a @ ref)
        extra = np.maximum(0, (g+3*Q-1)//(3*Q)-f)
        rho = (np.sum(2*f+extra, axis=1)+15)//16 + w*4096
        if t == 0:
            rho.fill(0)
        all_a.append(a)
        all_rho.append(rho)
        all_w.append(w)
    return b, np.stack(all_a), np.stack(all_rho), np.stack(all_w), curve


def cone(v, eps):
    n = len(v)//2
    b, a, rho, mass, curve = bank(n)
    xz = [w-2**47 for w in v]
    # Exact round-half-even, with an extra unit in every radius if needed.
    rounded = np.array([round(F(w, 65536)) for w in xz], dtype=np.int64)
    x, z = rounded.reshape(2, n)
    e = (eps+65535)//65536+int(any(w % 65536 for w in xz))
    need(max(abs(rounded)) <= E and 0 <= e <= E, "kernel input")
    radius = rho+e*mass
    forward = a@x - b@z
    backward = (a@z - b@x)[::-1]
    g = np.hstack([forward-radius, -forward-radius, backward-radius[::-1], -backward-radius[::-1]])
    c = np.tile(curve, 4)
    q = 1 << 30
    # Necessary screen on both endpoints. Resolve BOTH sides of every surviving cell.
    spans = []
    for i in np.where(~(np.minimum(g[1:], g[:-1]) > c//4).any(axis=1))[0]:
        l, r = 0, q
        for k in np.where(np.maximum(g[i], g[i+1]) > 0)[0]:
            bend, start, stop = int(c[k]), int(g[i, k]), int(g[i+1, k])
            lo, hi = roots(bend, stop-start-bend, start, q, False)
            l, r = max(l, lo), min(r, hi)
            if l > r:
                break
        if l <= r:
            spans.extend(((int(i)-16)*q+l, (int(i)-16)*q+r))
    return [min(spans)/(q*Q), max(spans)/(q*Q)] if spans else [-.5, .5]


def trig(numerator, denominator):
    """Fixed point exp(i*x) by reduced-argument Taylor and 12 angle doublings."""
    need(abs(numerator) <= 64*denominator, "trig argument")
    real, imag = W, 0
    for j in range(20, 0, -1):
        den = denominator*4096*j
        real, imag = W-(numerator*imag)//den, (numerator*real)//den
    for _ in range(12):
        real, imag = (real*real-imag*imag)//W, 2*real*imag//W
    return real, imag


def ideal(profile, shift):
    """Enclose simulated observations from the continuous profile, independent of _truth."""
    h = kernels()[3]
    values = profile["values262144"]
    edges = profile["edges64"]
    need(len(edges)+1 == len(values) <= 26 and all(x < y for x, y in pairwise(edges)),
         "profile knots")
    modes = []
    for a, w, p in profile["modes"]:
        need(32 <= w <= 768, "frequency")
        # exp(-9 omega^2/32) sinc(omega/2), omega=w/128.
        gain = density(18*w)*trig(w, 256)[1]*256//(w*W)
        modes.append((a*gain, w, p))

    def integrated(j):
        return h[j] if abs(j) < 512 else max(0, j)*W//64

    out = []
    for i in range(-8, 9):
        x = 64*i+shift
        total = values[0]*W
        for j, edge in enumerate(edges):
            total += (values[j+1]-values[j])*(integrated(x-edge+32)-integrated(x-edge-32))
        for a, w, p in modes:
            total += a*trig(w*x+64*p, 8192)[0]//W
        out.append(total//2**18)
    return out
