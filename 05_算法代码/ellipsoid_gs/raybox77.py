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
    if isinstance(x, Fraction) and type(x.numerator) is int and type(x.denominator) is int:
        return x
    if hasattr(x, "as_integer_ratio"):
        n, d = x.as_integer_ratio()
    else:
        q = Fraction(x)
        n, d = q.numerator, q.denominator
    return Fraction(int(n), int(d))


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
    """One integer scale for mass and one for depth. No gcd in the main scan."""
    from math import lcm, prod
    order = tuple(sorted(range(len(z)), key=z.__getitem__))
    depth = lcm(*(x.denominator for x in z))
    Z = [x.numerator*(depth//x.denominator) for x in z]
    units = [lcm(x.denominator, y.denominator) for x, y in zip(first, last)]
    Q = prod(units)
    front = [x.numerator*(u//x.denominator) for x, u in zip(first, units)]
    back = [x.numerator*(u//x.denominator) for x, u in zip(last, units)]
    a, b = window
    limited = a != 0 or b != 1

    def tail(start, trans):
        # trans has an unconsumed factor units[j] for every j in this suffix.
        m = 0
        for j in range(start, len(order)):
            i = order[j]
            hit = trans//units[i]*back[i]
            m += hit*Z[i]
            trans -= hit
            if not trans:
                break
        return trans, m

    best = None

    def test(y, p, k, part=None, den=1):
        nonlocal best
        if not p:
            return
        if limited and (a.numerator*Q*den > p*a.denominator or
                        b.numerator*Q*den < p*b.denominator):
            return
        if best is None or (y*best[1] < best[0]*p if minimize else y*best[1] > best[0]*p):
            best = (y, p, k, part, den)

    t, y = tail(0, Q)
    test(y, Q-t, 0)
    prefix, m = Q, 0
    for k, i in enumerate(order):
        u, x, r = units[i], front[i], back[i]
        w = prefix//u
        prefix = w*(u-x)
        old_m = m
        m += w*x*Z[i]
        if r != x:
            if r == u:
                # Only after an opaque row must the hidden suffix be rebuilt.
                # Stop at the next opaque back-row, so at most n visits overall.
                new_t, far = tail(k+1, prefix)
            else:
                new_t = t//(u-r)*(u-x)
                far = (y-old_m-w*r*Z[i])//(u-r)*(u-x)
            new_y = m+far
            if limited and new_t != t:
                for target in window:
                    ratio = (Q*target-(Q-t))/(t-new_t)
                    if 0 < ratio < 1:
                        num, den = ratio.numerator, ratio.denominator
                        opacity = Fraction(r*den+(x-r)*num, u*den)
                        test(y*den+num*(new_y-y), (Q-t)*den+num*(t-new_t),
                             k, opacity, den)
            test(new_y, Q-new_t, k+1)
            t, y = new_t, new_y
        if not prefix:
            break
    if best is None:
        return None
    num, p, cut, partial, den = best
    return _hit(z, first, last, order, cut, partial,
                Fraction(num, depth*p), Fraction(p, Q*den))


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


class Edge(NamedTuple):
    """Signed change of (second depth - first depth), in the depth unit."""
    before: Fraction
    outer: tuple
    separate: tuple
    shared: tuple
    fixed_order: bool


def _profile(x, peak, cap, cutoff, upper):
    # x is half the squared Mahalanobis distance. Bound exp(+x) with a
    # positive Taylor sum, then invert. For x >= 6 the R370 cutoff already wins.
    if x >= 6:
        return Fraction(0)
    q = 1 << 56
    a = x*q
    w = Fraction(a.__floor__() if upper else a.__ceil__(), q)
    if not w:
        return min(cap, peak) if peak >= cutoff else Fraction(0)
    # Partial sum through degree 44. For the upper bound on exp, bound
    # the remainder starting at degree 45 by a geometric series.
    p = Fraction(1) if upper else 1+w/45/(1-w/46)
    for j in range(44, 0, -1):
        p = 1+w*p/j
    value = min(cap, peak/p)
    if value < cutoff:
        return Fraction(0)
    r = value*q
    return min(cap, Fraction(r.__ceil__() if upper else r.__floor__(), q))


def footprint(dx, dy, screen, peak, disparity=(0, 0), *, may_drop=False):
    """Enclose effective alpha of an ideal R370 pixel over a disparity interval.

    dx,dy = pixel minus original projected centre (px).
    screen = (xx,xy,yy) including the fixed image-plane filter (px²).
    Pass the disparity increment for the right view, (0,0) for the left.
    The interval assumes a fixed positive definite footprint and real arithmetic.
    """
    x, y, a = map(_q, (dx, dy, peak))
    xx, xy, yy = map(_q, screen)
    l, u = map(_q, disparity)
    det = xx*yy-xy*xy
    if l > u or xx <= 0 or det <= 0 or not 0 <= a <= 1:
        raise ValueError("invalid disparity, covariance or opacity")
    v, w = x+l, x+u
    near = min(w, max(v, xy*y/yy))

    def power(t):
        return (yy*t*t-2*xy*y*t+xx*y*y)/(2*det)
    cap, cutoff = Fraction(99, 100), Fraction(1, 255)
    low = Fraction(0) if may_drop else _profile(max(power(v), power(w)), a, cap, cutoff, False)
    return low, _profile(power(near), a, cap, cutoff, True)


def prefix_outer(outer, depth_span, tau, *, before, cap=1):
    """Enclose a positive-mass early-stopped prefix of a *sorted* full ray.

    before=True: test the next transmittance and discard the triggering hit.
    before=False: include that hit. cap bounds every accepted or tested alpha.
    Assumes stopping only at transmittance < tau (or no stopping).
    """
    if outer is None:
        return None
    lo, hi = map(_q, outer)
    near, far = map(_q, depth_span)
    t, a = map(_q, (tau, cap))
    if not (0 < near <= lo <= hi <= far and 0 <= a <= 1 and 0 <= t < 1):
        raise ValueError("invalid enclosure, depth span, cap or threshold")
    if before and t and t >= 1-a:
        return None  # the first hit itself could already be discarded
    r = t/(1-a) if before and t else t
    return max(near, (lo-r*far)/(1-r)), hi


def _weights(z, a):
    trans = Fraction(1)
    w = [Fraction(0)]*len(z)
    for j in sorted(range(len(z)), key=z.__getitem__):
        w[j] = a[j]*trans
        trans -= w[j]
    if trans == 1:
        return None
    return tuple(x/(1-trans) for x in w)


def _tv(old, low, high):
    # Guaranteed common mass on identical nonempty subsets after conditioning.
    x = y = z = Fraction(1)
    for a, b, c in zip(old, low, high, strict=True):
        miss = 1-max(a, c)
        x *= miss+min(a, b)
        y *= miss
        z *= 1-c
    u = Fraction(1)
    for a in old:
        u *= 1-a
    return 1-(x-y)/(1-min(u, z))


def edge_change(z, z_lo, z_hi, first, second, *, coverage_floor=0):
    """Shared-kernel signed edge drift, full composition, exact rational bounds.

    Each pixel is (old_alpha, new_alpha_lo, new_alpha_hi). Use a common ID list.
    Returns None if old or new coverage cannot be guaranteed above the floor.
    """
    z = tuple(map(_q, z))
    lower, upper = tuple(map(_q, z_lo)), tuple(map(_q, z_hi))
    floor = _q(coverage_floor)
    if not 0 <= floor < 1 or len(z) != len(lower) or any(x <= 0 for x in z):
        raise ValueError("invalid reference depth or coverage floor")
    if not z:
        if upper or any(len(a) for p in (first, second) for a in p):
            raise ValueError("length mismatch")
        return None

    def pixel(bundle):
        old, l, u = bundle
        _, _, a, _ = _check(z, z, old, old, _q)
        _, _, l, u = _check(lower, upper, l, u, _q)
        for v in (a, l):
            trans = Fraction(1)
            for t in v:
                trans *= 1-t
            if 1-trans <= floor:
                return None
        w = _weights(z, a)
        ref = sum(x*y for x, y in zip(z, w))
        box = raybox(lower, upper, l, u)
        return a, ref, box.outer, _tv(a, l, u)

    left, right = pixel(first), pixel(second)
    if left is None or right is None:
        return None
    p, oldp, (p0, p1), rp = left
    q, oldq, (q0, q1), rq = right
    base = oldq-oldp
    separate = q0-p1-base, q1-p0-base
    spread = max(upper)-min(lower)
    extra = (rp+rq)*spread
    order = sorted(range(len(z)), key=lambda i: (lower[i], upper[i]))
    fixed = all(upper[i] <= lower[j] for i, j in zip(order, order[1:]))
    if fixed:
        # Use a single order valid throughout the new box, including ties.
        dummy = [0]*len(z)
        for k, j in enumerate(order):
            dummy[j] = k
        wp, wq = _weights(dummy, p), _weights(dummy, q)
        inc = [(b-a)*l for a, b, l in zip(wp, wq, lower)]
        end = [(b-a)*u for a, b, u in zip(wp, wq, upper)]
        lo = sum(map(min, inc, end))-base
        hi = sum(map(max, inc, end))-base
    else:
        moves = max(b-a for a, b in zip(z, upper))-min(b-a for a, b in zip(z, lower))
        hi = moves*_tv(p, q, q)
        lo = -hi
    shared = lo-extra, hi+extra
    result = max(shared[0], separate[0]), min(shared[1], separate[1])
    if result[0] > result[1]:
        raise ArithmeticError("inconsistent joint enclosures")
    return Edge(base, result, separate, shared, fixed)


class ActionEdge(NamedTuple):
    status: str
    outer: tuple | None
    counts: tuple


def _block(actions):
    """Two unnormalized moments and transmittances for one action vector."""
    ordered = sorted(actions, key=lambda r: r[0])
    def one(j):
        t, m = Fraction(1), Fraction(0)
        for row in ordered:
            m += t*row[j]*row[0]
            t *= 1-row[j]
        return t, m
    return one(1), one(2)


def action_edge(options, *, limit=256, coverage_floor=0):
    """Enclose signed drift (pixel 2 minus 1) across joint per-kernel choices.

    options[i][k] = (centre_depth, effective_alpha_1, effective_alpha_2).
    k=0 is the old value at both pixels. Every kernel chooses ONE action.
    Complete sorted compositing. Discrete actions only, not path interpolation.
    limit caps the product of action counts per depth-overlap component.
    """
    from itertools import product
    from math import prod
    floor = _q(coverage_floor)
    if not 0 <= floor < 1 or not isinstance(limit, int) or limit < 1:
        raise ValueError("invalid coverage floor or action limit")
    ranges = []
    for choices in options:
        rows = tuple(dict.fromkeys(tuple(map(_q, row)) for row in choices))
        if not rows or any(z <= 0 or not (0 <= a <= 1 and 0 <= b <= 1) for z, a, b in rows):
            raise ValueError("invalid kernel actions")
        if any(a or b for _, a, b in rows):
            depths = [row[0] for row in rows]
            ranges.append((min(depths), max(depths), rows))
    if not ranges:
        return ActionEdge("missing", None, ())
    groups, right = [], Fraction(0)
    for l, u, rows in sorted(ranges, key=lambda x: x[:2]):
        if l >= right:
            groups.append([])
        groups[-1].append(rows)
        right = max(u, right)
    counts = tuple(prod(map(len, g)) for g in groups)
    if max(counts) > limit:
        return ActionEdge("limit", None, counts)
    tables = [[_block(choice) for choice in product(*g)] for g in groups]
    old = _block([rows[0] for _, _, rows in ranges])
    extrema = []
    for j in (0, 1):
        # A bigger permissible optical gap may make even the baseline insufficient.
        if prod(max(r[j][0] for r in tab) for tab in tables) >= 1-floor:
            return ActionEdge("missing", None, counts)
        ref = old[j][1]/(1-old[j][0])
        following, lo, hi = Fraction(0), Fraction(1), Fraction(1)
        suffix = []
        for tab in reversed(tables):
            suffix.append((following, lo, hi))
            t, m = tab[0][j]
            following = m-ref*(1-t)+t*following
            lo *= min(r[j][0] for r in tab)
            hi *= max(r[j][0] for r in tab)
        signals = []
        l, u = Fraction(1), Fraction(1)
        for tab in tables:
            tail, a, b = suffix.pop()
            t0, m0 = tab[0][j]
            terms = []
            for row in tab:
                t, m = row[j]
                gain = m-m0+(t-t0)*(ref+tail)
                x = l*gain/(1-l*t*a)
                y = u*gain/(1-u*t*b)
                terms.append((min(x, y), max(x, y)))
            signals.append(terms)
            l *= min(r[j][0] for r in tab)
            u *= max(r[j][0] for r in tab)
        extrema.append(signals)
    lower, upper = Fraction(0), Fraction(0)
    for p, q in zip(*extrema, strict=True):
        lower += min(y[0]-x[1] for x, y in zip(p, q, strict=True))
        upper += max(y[1]-x[0] for x, y in zip(p, q, strict=True))
    return ActionEdge("ok", (lower, upper), counts)
