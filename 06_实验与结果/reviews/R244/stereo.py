"""Independent 3-D polytope and quadratic checks of the two stereo examples."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import lcm

RIGHT = (2, 6, 3, 8, 4, 7, 1)
SMALL = (0, 0, 1, 1, 0)


def vertices(rows):
    """Solve three active planes by integer Cramer's rule; bounded cells only."""
    integral = []
    for row in rows:
        scale = lcm(*(x.denominator for x in row))
        integral.append(tuple(int(scale*x) for x in row))
    out = set()
    for first, second, third in combinations(integral, 3):
        a, b, c, r = first
        d, e, f, s = second
        g, h, i, t = third
        det = a*(e*i-f*h) + b*(f*g-d*i) + c*(d*h-e*g)
        if not det:
            continue
        x = r*(e*i-f*h) + s*(c*h-b*i) + t*(b*f-c*e)
        y = r*(f*g-d*i) + s*(a*i-c*g) + t*(c*d-a*f)
        z = r*(d*h-e*g) + s*(b*g-a*h) + t*(a*e-b*d)
        if det < 0:
            x, y, z, det = -x, -y, -z, -det
        if all(k*x+l*y+m*z <= det*n for k, l, m, n in integral):
            out.add((F(x, det), F(y, det), F(z, det)))
    return sorted(out)


def signal(r, d):
    step = 1 if d >= 0 else -1
    return [r[i]+abs(d)*(r[i+step]-r[i]) for i in range(1, len(r)-1)]


def observed(r, left, k, eta_l, eta_r, low, high):
    # Unknowns are (displacement, reciprocal gain, scaled bias).
    segments = []
    for good in combinations(range(1, len(r)-1), len(r)-2-k):
        for direction in (-1, 1):
            rows = [(direction, 0, 0, 1), (-direction, 0, 0, 0),
                    (0, -high, 0, -1), (0, low, 0, 1)]
            for i in good:
                slope = direction*(r[i+direction]-r[i])
                for s in (-1, 1):
                    rows.append((-s*slope, s*left[i-1]-eta_l, -s, s*r[i]+eta_r))
            points = vertices(rows)
            if points:
                for d, inv, v in points:
                    values = signal(r, d)
                    assert sum(abs(l - (z+v)/inv) > eta_l+eta_r/inv
                               for l, z in zip(left, values, strict=True)) <= k
                segments.append((points[0][0], points[-1][0]))
    merged = []
    for l, h in sorted(segments):
        if not merged or merged[-1][1] < l:
            merged.append([l, h])
        else:
            merged[-1][1] = max(merged[-1][1], h)
    return merged


def test_observed():
    l = (10, 12, 25, 12, 9)
    x = [observed(RIGHT, l, 1, 0, 0, 1, 3)]
    x.extend(observed(RIGHT, l, i, F(1, 8), F(1, 16), 1, 3) for i in range(3))
    assert x == [[[F(1, 2), F(1, 2)]], [], [[F(115, 264), F(59, 88)]],
                 [[F(91, 216), F(17, 24)]]]
    r = tuple(2**i for i in range(7))
    l = tuple(2*j for j in r[1:-1])
    opt = [observed(r, l, 0, 0, 0, a, 2) for a in (1, 2)]
    assert opt == [[[0, 1]], [[0, 0]]]
    return dict(five=x, exponential_unknown_known=opt)


def paired_rows(r, s, t):
    # In (q,d,p=q*d'), eliminate the common brightness difference exactly.
    rows = [(1, 0, 0, 3), (-1, 0, 0, -1), (0, s, 0, 1), (0, -s, 0, 0),
            (-1, 0, t, 0), (0, 0, -t, 0)]
    for i, j in combinations(range(1, len(r)-1), 2):
        h = r[i]-r[j]
        b, c = s*(r[i+s]-r[j+s]-h), t*(r[i+t]-r[j+t]-h)
        for a in (-1, 1):
            rows.append((-8*a*h-1, 8*a*b, -8*a*c, 5-8*a*h))
    return rows


def forms(s, t):
    # Max over these linear forms in (d,d') gives free / strict pair radius.
    free = [(F(j, 2), F(-j, 2)) for j in (-1, 1)]
    strict = free + [(j-s, -j) for j in (-1, 1)] + [(j, -j-t) for j in (-1, 1)]
    return free, strict


def common_image(r, q, d, p, good=None):
    # Return an actual common observation with gains 1,q and explicit biases.
    r1, r2 = signal(r, d), signal(r, p/q)
    if good is None:
        good = list(range(len(r1)))
    z = [r1[i]-q*r2[i] for i in good]
    b = -(max(z)+min(z))/2
    e, f = F(3, 16), F(1, 8)+q/16
    left = []
    other = sorted(set(range(len(r1)))-set(good))
    for i, (u, v) in enumerate(zip(r1, r2, strict=True)):
        if i in good:
            l, h = max(u+b-e, q*v-f), min(u+b+e, q*v+f)
            assert l <= h
            left.append((l+h)/2)
        else:
            left.append(u+b if i == other[0] else q*v)
    assert sum(abs(l-v-b) > e for l, v in zip(left, r1)) <= len(other)//2
    assert sum(abs(l-q*v) > f for l, v in zip(left, r2)) <= len(other)//2
    return dict(q=q, d=d, d_prime=p/q, b=b, left=left)


def paired_five():
    # If each mixed coefficient in a quadratic form is nonpositive,
    # it is nonpositive throughout the convex hull. No edge maximizer is assumed.
    goals = (F(1572, 8159), F(9, 41))
    witnesses, counts = {}, []
    for s, t in product((-1, 1), repeat=2):
        corners = vertices(paired_rows(RIGHT, s, t))
        counts.append(len(corners))
        for value, terms in zip(goals, forms(s, t), strict=True):
            for a, b in terms:
                for u, v in combinations_with_replacement(corners, 2):
                    q, d, p = u
                    w, e, z = v
                    mixed = a*(q*e+w*d) + b*(p+z) - value*(q+w)
                    assert mixed <= 0, (s, t, value, a, b, mixed, u, v)
                    if mixed == 0 and u == v:
                        witnesses[str(value)] = common_image(RIGHT, *u)
    assert len(witnesses) == 2
    # With one bad point, intersect scalar inequalities at opposite endpoints.
    for good, d in product(combinations(range(5), 3), (F(-1), F(1))):
        lo, hi = F(1), F(3)
        x, y = signal(RIGHT, d), signal(RIGHT, -d)
        for i, j in product(good, repeat=2):
            a, b = 8*(y[j]-y[i])-1, 5-8*(x[i]-x[j])
            if a > 0:
                hi = min(hi, b/a)
            elif a < 0:
                lo = max(lo, b/a)
            elif b < 0:
                hi = F(0)
        if lo <= hi:
            one_bad = common_image(RIGHT, lo, d, -lo*d, good)
            one_bad["good_zero_based"] = good
            break
    else:
        raise AssertionError("no witness at opposite endpoints")
    return dict(vertices=counts, goals=witnesses, k_one=one_bad)


def paired_three():
    vertex_best = F(0)
    for s, t in product((-1, 1), repeat=2):
        corners = vertices(paired_rows(SMALL, s, t))
        vertex_best = max(vertex_best, *(abs(d-p/q)/2 for q, d, p in corners))
    assert vertex_best == F(3, 8)
    interior = common_image(SMALL, F(7, 6), F(-11, 16), F(1, 12))
    assert abs(interior["d_prime"]-interior["d"])/2 == F(85, 224) > vertex_best
    # Test the constructive family directly in pixel coordinates.
    for i in range(65):
        q = 1 + F(i, 32)
        common_image(SMALL, q, (3*q-9)/8, (q-1)/2)
    y = F(1, 32)
    q = 1/(1-2*y)
    tau_sq = F(86, 44**2)
    slope = 1 - 3/(4*(1-2*y)**2)
    rad = y/slope
    assert rad*rad == y*y + tau_sq
    candidate = common_image(SMALL, q, (3*q-9)/8, q*y)
    exact = y-candidate["d"]-rad
    assert exact == F(239, 440) > F(1, 2)
    return dict(best_vertex=vertex_best, larger=interior, tau_squared=tau_sq,
                protected=exact, witness=candidate)
