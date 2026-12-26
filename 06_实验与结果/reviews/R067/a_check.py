"""Independent A exclusion check for submitted hulls. Never import A's search or kernel code."""
from __future__ import annotations

from functools import lru_cache
from math import isqrt

from b_check import F, need, observations, ref, unit

np = ref.np
E, P, Q = ref.E, ref.P, ref.Q
SUB = 4096
SCALE = Q*SUB


@lru_cache(maxsize=2)
def witnesses(n):
    b, fit, rho, _, curve = ref.bank(n)
    fixed = np.broadcast_to(b, fit.shape)
    y = np.hstack((fit, fixed))
    z = np.hstack((fixed, fit[::-1]))
    r = np.hstack((rho, rho[::-1]))
    mass = z.sum(axis=2)
    ok = (mass.min(axis=0) >= P//4) & (r.max(axis=0) <= 5*E*P)
    need(np.any(ok), "empty independent bank")
    return (y[:, ok], z[:, ok], r[:, ok], mass[:, ok], np.tile(curve, 2)[ok])


def loose(yc, zc, ry, rz, nz, curve):
    """Enumerate all cells and use outward integer roots; paper's 3/8 applies only to z."""
    g = yc-zc
    radius = ry+rz+nz*(3*E//8)
    gap = np.hstack([g-radius, -g-radius])
    c = np.concatenate((curve, curve))
    feasible = []
    for j in range(Q):
        u, v = gap[j], gap[j+1]
        if np.any(4*np.minimum(u, v) > c):
            continue
        l, h = 0, SUB
        for i in np.where(np.maximum(u, v) > 0)[0]:
            a = int(c[i])
            need(a > 0, "zero variation")
            # q(r) = a*r^2 + b*r + d
            d = int(u[i])
            b = int(v[i])-a-d
            det = b*b-4*a*d
            if det < 0:
                l, h = 1, 0
                break
            r = isqrt(det)
            high = r+int(r*r != det)
            l = max(l, ((-b-high)*SUB)//(2*a))
            h = min(h, -((b-high)*SUB//(2*a)))
            if h < l:
                break
        if l <= h:
            feasible.extend([j*SUB+l, j*SUB+h])
    return (min(feasible), max(feasible)) if feasible else (0, SCALE)


def prepare(y, z, eps):
    data, e, scale = observations(y, z, eps)
    need(8*e <= scale, "unsupported eps")
    rounded = [round(F(v*E, scale))-E//2 for v in data]
    need(max(map(abs, rounded)) <= E, "unsupported reading")
    x, w = np.array(rounded, dtype=np.int64).reshape(2, -1)
    err = (E*e+scale-1)//scale+1
    a, b, rho, mass, curve = witnesses(len(x))
    norm = abs(b).sum(axis=2)
    yc, zc = a@x, b@w
    ry, rz = rho+abs(a).sum(axis=2)*err, norm*err
    inflated = loose(yc, zc, ry, rz, norm, curve)
    lines = [((yc-ry)*15-(zc+rz)*k)//mass for k in (12, 20)]
    lines += [-(((ry*-1-yc)*15+(zc-rz)*k)//mass) for k in (12, 20)]
    lines = np.stack(lines, axis=1)
    denom = np.minimum(mass[1:], mass[:-1])
    pad = (15*curve+4*denom-1)//(4*denom)
    cells = np.empty_like(lines[:-1])
    cells[:, :2] = np.minimum(lines[1:, :2], lines[:-1, :2])-pad[:, None]
    cells[:, 2:] = np.maximum(lines[1:, 2:], lines[:-1, 2:])+pad[:, None]
    return inflated, (lines, mass, curve, cells)


def subcell(spec, j, k, suffix):
    """Use exact mass-adjusted time and rational curvature before the last rounding."""
    lines, mass, curve, _ = spec
    first, last = lines[j].astype(object), lines[j+1].astype(object)
    w0, w1 = (SUB-k)*mass[j].astype(object), k*mass[j+1].astype(object)
    total = w0+w1
    mixed = w0*first+w1*last
    point = last if suffix else first
    peak = max(SUB//2, k) if suffix else min(SUB//2, k)
    d = np.minimum(mass[j], mass[j+1]).astype(object)*SUB**2
    pad = (15*curve.astype(object)*peak*(SUB-peak)+d-1)//d
    lo = np.minimum(point[:2], mixed[:2]//total)-pad
    hi = np.maximum(point[2:], -((-mixed[2:])//total))+pad
    return np.vstack([lo, hi]).astype(np.int64)


def excludes(cell, shared):
    """An exact contradiction for a superset of the continuous subcell's strips."""
    if shared:
        cell = np.column_stack((cell, [-3*E, 0, 0, 5*E]))
    l, r, a, b = cell
    if np.minimum(l, r).max() > np.maximum(a, b).min():
        return True
    if not shared:
        # Cross product, strict dominance on both ends by the same pair.
        return bool(np.any((l[:, None] > a) & (r[:, None] > b)))
    # Sweep lambda upwards, at each rational endpoint use the most violated pair.
    # Positive at current point and at 1 rules out all remaining lambda.
    low = list(zip(l.tolist(), r.tolist()))
    high = list(zip(a.tolist(), b.tolist()))
    p, q = 0, 1
    for _ in range(len(low)*len(high)+1):
        def at(row):
            return row[0]*(q-p)+row[1]*p
        lower, upper = max(low, key=at), min(high, key=at)
        if at(lower) <= at(upper):
            return False
        if lower[1] > upper[1]:
            return True
        x = lower[0]-upper[0]
        y = x+upper[1]-lower[1]
        need(0 < x <= y and p*y < q*x, "lambda did not advance")
        p, q = x, y
    raise ValueError("exhausted all line intersections")


def ticks(row):
    need(len(row) == 2, "A pair")
    out = []
    for endpoint in row:
        p, q = unit(endpoint)
        need((p*SCALE) % q == 0, "outside A ticks")
        out.append((p*SCALE)//q+SCALE//2)
    need(0 <= out[0] <= out[1] <= SCALE, "A interval")
    return tuple(out)


def audit(y, z, eps, triple):
    """Check what was actually excluded, not which bisection path was taken."""
    need(len(triple) == 3, "A outputs")
    baseline, spec = prepare(y, z, eps)
    need(ticks(triple[0]) == baseline, "inflated hull")
    proof = {}
    for shared in (False, True):
        start, end = ticks(triple[1+int(shared)])
        need(baseline[0] <= start <= end <= baseline[1], "unexpected A widening")
        whole = partial = 0
        for suffix, cut in ((False, start), (True, end)):
            if cut == baseline[int(suffix)]:
                continue
            j, k = divmod(cut, SUB)
            cells = range(j+int(k != 0), Q) if suffix else range(j)
            for t in cells:
                need(excludes(spec[-1][t], shared), ("A full cell", shared, t))
                whole += 1
            if k:
                need(excludes(subcell(spec, j, k, suffix), shared), ("A subcell", shared, j, k, suffix))
                partial += 1
        proof["shared" if shared else "pair"] = whole, partial
    return proof
