"""R375. Bounds on opacity-normalized, re-sorted centre depth.

No visibility masks, alpha cutoff or early termination are applied here. Supply
intervals on *effective* alphas including zeros for potentially absent hits.
"""
from decimal import Context, Decimal, MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from math import inf, isfinite, nextafter
from typing import NamedTuple


class Hit(NamedTuple):
    D: object
    coverage: object
    z: tuple
    alpha: tuple
    order: tuple


class Bounds(NamedTuple):
    minimum: Hit | None
    maximum: Hit | None
    unanswered: bool
    outer: tuple | None


def _q(x):
    if isinstance(x, bool):
        raise TypeError("expected a real number")
    if hasattr(x, "as_integer_ratio"):
        return Fraction(*x.as_integer_ratio())
    return Fraction(x)


def _binary(x):
    if isinstance(x, bool):
        raise TypeError("expected a real number")
    a = float(x)
    if not isfinite(a):
        raise ValueError("non-finite input")
    return a


def _check(zl, zh, al, ah, convert):
    data = tuple(tuple(map(convert, row)) for row in (zl, zh, al, ah))
    for a, b, c, d in zip(*data, strict=True):
        if not (0 < a <= b and 0 <= c <= d <= 1):
            raise ValueError("expected 0 < z_lo <= z_hi and 0 <= a_lo <= a_hi <= 1")
    return data


def _hit(z, first, last, order, cut, partial, value, p):
    alpha = list(last)
    for i in order[:cut]:
        alpha[i] = first[i]
    if partial is not None:
        alpha[order[cut]] = partial
    return Hit(value, p, z, tuple(alpha), order)


def _exact(z, first, last, minimize, window):
    """Exact rational arithmetic. Remove the suffix head by exact division only."""
    order = tuple(sorted(range(len(z)), key=z.__getitem__))
    a, b = window

    def tail(start):
        # Rebuilt only just after an opaque head. Each row is visited at most once.
        trans, m = Fraction(1), Fraction(0)
        for j in range(start, len(order)):
            i = order[j]
            w = trans*last[i]
            m += w*z[i]
            trans -= w
            if not trans:
                break
        return 1-trans, m

    best = None

    def test(y, p, k, partial=None):
        nonlocal best
        if not p or p < a or p > b:
            return
        if best is None or (y < best[0]*p if minimize else y > best[0]*p):
            best = (y/p, p, k, partial)

    p, y = tail(0)
    test(y, p, 0)
    t, m = Fraction(1), Fraction(0)
    for k, i in enumerate(order):
        # p,y denote the combined quantities at cut k, not an isolated suffix.
        if last[i] == 1:
            r, v = tail(k+1)
            new_p = 1-t*(1-first[i])*(1-r)
            new_y = m+t*(first[i]*z[i]+(1-first[i])*v)
        else:
            # Change the current opacity; all farther weights scale by one ratio.
            scale = (1-first[i])/(1-last[i])
            new_p = 1-(1-p)*scale
            new_y = m+t*first[i]*z[i]+scale*(y-m-t*last[i]*z[i])
        if window != (0, 1):
            for target in window:
                if min(p, new_p) < target < max(p, new_p):
                    u = (target-p)/(new_p-p)
                    test(y+u*(new_y-y), target, k, last[i]+u*(first[i]-last[i]))
        test(new_y, new_p, k+1)
        m += t*first[i]*z[i]
        t *= 1-first[i]
        p, y = new_p, new_y
        if not t:
            break
    if best is None:
        return None
    value, p, cut, partial = best
    return _hit(z, first, last, order, cut, partial, value, p)


def _stream(z, first, last, order, ctx):
    """One-sided rounded P and M for every cut. Only nonnegative operations."""
    mul, add, sub = ctx.multiply, ctx.add, ctx.subtract
    one, zero = Decimal(1), Decimal(0)
    p, m = zero, zero
    suffix = [(p, m)]
    for i in reversed(order):
        a = last[i]
        t = sub(one, a)
        p, m = add(a, mul(t, p)), add(mul(a, z[i]), mul(t, m))
        suffix.append((p, m))
    yield suffix.pop()
    t, p, m = one, zero, zero
    for i in order:
        a = first[i]
        w = mul(t, a)
        t = mul(t, sub(one, a))
        p = add(p, w)
        m = add(m, mul(w, z[i]))
        r, u = suffix.pop()
        yield add(p, mul(t, r)), add(m, mul(t, u))


def _out(x, up):
    """Outward conversion for a strictly positive, depth-clipped Decimal."""
    y = float(x)
    d = Decimal.from_float(y)
    if (up and d < x) or (not up and d > x):
        y = nextafter(y, inf if up else -inf)
    return y


def _approx(z, first, last, minimize):
    # Conversion from binary64 to Decimal is exact. Never subtract rounded coverage.
    order = tuple(sorted(range(len(z)), key=z.__getitem__))
    args = [tuple(map(Decimal.from_float, v)) for v in (z, first, last)]
    opts = dict(prec=40, Emin=MIN_EMIN, Emax=MAX_EMAX)
    down = Context(rounding=ROUND_FLOOR, **opts)
    up = Context(rounding=ROUND_CEILING, **opts)
    low, high = args[0][order[0]], args[0][order[-1]]
    pairs = zip(_stream(*args, order, down), _stream(*args, order, up), strict=True)
    best = None
    for cut, ((pl, ml), (pu, mu)) in enumerate(pairs):
        if not pu:
            continue
        if not pl:
            raise ArithmeticError("coverage below internal dynamic range")
        value = max(low, down.divide(ml, pu)) if minimize else min(high, up.divide(mu, pl))
        if best is None or (value < best[0] if minimize else value > best[0]):
            best = value, cut, pl
    value, cut, mass = best
    return (_hit(z, first, last, order, cut, None, float(value), float(mass)),
            _out(value, not minimize))


def raybox(z_lo, z_hi, a_lo, a_hi, *, mode="exact", coverage=(0, 1)):
    """Two extremal hits and their conservative depth enclosure.

    exact: use Fraction, optionally restricting to a closed total coverage window.
    float: first convert inputs to finite binary64; approximate witnesses and
    depths, but outer encloses the ideal extrema of those binary64 inputs.
    unanswered refers to the original box, even if filtering by coverage.
    If no positive allowed coverage exists, both hits and outer are None.
    """
    if mode not in ("exact", "float"):
        raise ValueError("unknown arithmetic mode")
    z0, z1, lo, hi = _check(z_lo, z_hi, a_lo, a_hi, _q if mode == "exact" else _binary)
    a, b = map(_q, coverage)
    if not 0 <= a <= b <= 1 or (mode == "float" and (a, b) != (0, 1)):
        raise ValueError("use exact mode for restrictions within [0,1]")
    missing = not any(lo)
    if not any(hi):
        return Bounds(None, None, True, None)
    if mode == "exact":
        low = _exact(z0, hi, lo, True, (a, b))
        high = _exact(z1, lo, hi, False, (a, b))
        if (low is None) != (high is None):
            raise ArithmeticError("coverage inconsistency")
        return Bounds(low, high, missing, None if low is None else (low.D, high.D))
    low, lower = _approx(z0, hi, lo, True)
    high, upper = _approx(z1, lo, hi, False)
    return Bounds(low, high, missing, (lower, upper))
