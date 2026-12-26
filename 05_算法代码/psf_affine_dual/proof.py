"""Exact affine observation minima and E018 continuous spatial support bounds."""
from fractions import Fraction as F

from psf_displacement.proof import (Column, D, H, LIMIT, MASS, MAX_EVAL, S, inputs,
                                    require, result)

VERSION = "E021.affine_dual.1"
INFLATE, DIFF, FULL = "inflated", "difference", "affine"
CAP = {INFLATE: 6, DIFF: 18, FULL: 18}
BETA, EXTRA = F(1, 8), F(3, 8)
MIN_G, MAX_G = F(3, 4), F(5, 4)


def observations(y, z, eps):
    v, e = inputs(y, z, eps)
    require(len(v) in (18, 34), "expected two windows of length 9 or 17")
    return v, e


def correction(v, e, column, kind):
    """Change in the lower bound relative to unit gain and zero offset."""
    n = len(v)//2
    q = column[n:]
    mass = sum(map(abs, q))
    if kind == INFLATE:
        return -EXTRA*mass
    require(kind == FULL or (kind == DIFF and not sum(q)), "invalid offset cancellation")
    value = sum(k*x for k, x in zip(q, v[n:]))-e*mass
    slope = value-BETA*abs(sum(q))
    return slope/(MAX_G if slope >= 0 else MIN_G)-value


def separator(v, e, column, kind):
    # Column validates integer type, dimensions and mass before int64 math.
    plane = Column(v, e, column)
    plane.allowance += correction(v, e, column, kind)*(S*H)
    return plane


def gain_interval(v, e, hull):
    """Outward dyadic rounding of a necessary common gain range."""
    n = len(v)//2
    radius = max(map(abs, hull))
    pad = e+F(radius)*F(5, 9)
    # Each tuple contributes one lower and one upper affine bound on b.
    # The dummy tuple enforces -1/8 <= b <= 1/8.
    rows = [(-BETA, BETA, F(0), F(0))]
    for y, z in zip(v[:n], v[n:]):
        xlo, xhi = max(0, y-pad), min(1, y+pad)
        if xlo > xhi:
            return [0.75, 1.25]
        rows.append((z-e, z+e, xlo, xhi))
    lo, hi = MIN_G, MAX_G
    for lower, _, _, xmax in rows:
        for _, upper, xmin, _ in rows:
            # lower - g*xmax <= upper - g*xmin
            a, b = xmax-xmin, lower-upper
            if a > 0:
                lo = max(lo, b/a)
            elif a < 0:
                hi = min(hi, b/a)
            elif b > 0:
                return [0.75, 1.25]
    if lo > hi:
        return [0.75, 1.25]
    scale = 1 << 40
    return [(lo*scale//1)/scale, -(-hi*scale//1)/scale]


def report(v, e, mode, cuts):
    def segments(items):
        return [(c["ticks"][0], c["ticks"][-1]) for c in items]
    status, hull = result(segments(cuts))
    base = [cut for cut in cuts if cut["kind"] == INFLATE]
    return dict(version=VERSION, mode=mode, status=status, interval=hull, cuts=cuts,
                inflated=result(segments(base))[1] if mode != DIFF else None,
                gain=gain_interval(v, e, hull))


def verify(y, z, eps, certificate):
    """Replay every closed cut without SciPy, or raise ValueError."""
    v, e = observations(y, z, eps)
    c = certificate
    require(type(c) is dict and set(c) == {"version", "mode", "status", "interval",
                                          "inflated", "gain", "cuts"}, "certificate fields")
    mode = c["mode"]
    require(c["version"] == VERSION and type(mode) is str and mode in CAP, "unknown proof")
    cuts = c["cuts"]
    require(type(cuts) is list and len(cuts) <= CAP[INFLATE]+CAP[FULL], "too many cuts")
    counts = {key: 0 for key in CAP}
    used = 0
    for cut in cuts:
        require(type(cut) is dict and set(cut) == {"column", "kind", "ticks"}, "cut fields")
        kind, ticks = cut["kind"], cut["ticks"]
        require(type(kind) is str and (kind == mode or (mode == FULL and kind == INFLATE)),
                "wrong relaxation")
        counts[kind] += 1
        require(counts[kind] <= CAP[kind], "cut count")
        require(type(ticks) is list and 2 <= len(ticks) <= MAX_EVAL
                and all(type(x) is int and -LIMIT <= x <= LIMIT for x in ticks)
                and all(a < b for a, b in zip(ticks, ticks[1:])), "bad tick partition")
        used += len(ticks)
        require(used <= MAX_EVAL, "excessive certificate")
        plane = separator(v, e, cut["column"], kind)
        require(all(plane.proves(a, b) for a, b in zip(ticks, ticks[1:])), "unsupported cut")
    expected = report(v, e, mode, cuts)
    for key in ("interval", "inflated", "gain"):
        if expected[key] is not None:
            require(type(c[key]) is list and len(c[key]) == 2 and
                    all(type(k) in (float, int) for k in c[key]), "bad numeric field")
    require(c == expected, "wrong result")
    return tuple(expected["interval"])
