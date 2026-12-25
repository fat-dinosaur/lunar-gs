"""R036 independent audit of the synthetic PC01 claims, using exact arithmetic only."""
from fractions import Fraction as Q
from itertools import combinations, product

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

HALF, ONE = Q(1, 2), Q(1)
Z = (0, 0)
T = (Q(1, 8), Q(1, 8))
D = (Z, (1, 0), (-HALF, 1), (-HALF, -1))
R = (Z, (1, 0), (0, 1), (0, -1))
N = (Z, (0, 1), (1, HALF), (1, -HALF))
I = (1, 2, 3)
L = (Q(9, 40), Q(7, 40))
B = Q(7, 200)
H = Q(9, 4)
M, MC, C = Q(718, 1000), Q(718, 999), Q(657, 999)
A = tuple(product(*[(-x, x) for x in L]))


def dot(u, v):
    return u[0]*v[0]+u[1]*v[1]


def plus(u, v):
    return (u[0]+v[0], u[1]+v[1])


def mul(c, v):
    return (c*v[0], c*v[1])


def corners(c, r):
    return tuple(plus(c, v) for v in product((-r, r), repeat=2))


def w(p):
    return mul(ONE/(1-dot(p, T)), p)


def slope(v):
    return mul(ONE/(1+dot(v, T)), v)


def rho(i, v):
    return 1-dot(D[i], v)


def allowed(p):
    return all(abs(x) <= y for x, y in zip(p, L))


def Qsum(v):
    return sum(v, Q(0))


def bands(z, fixed=None):
    """Only the lower radial faces can cut the window, see review text.
    Project three basis positions for every plane, then bound translations.
    """
    assert 0 <= z <= Q('0.65')
    result = []
    for i in I:
        rows = []
        for p in A:
            def value(u):
                h = (z+dot(p, u))/(1-dot(p, T))
                return h-dot(R[i], u)
            c = value(Z)
            a, b = value((1, 0))-c, value((0, 1))-c
            loss = B*(abs(a)+abs(b)) if fixed is None else -dot((a, b), fixed)
            rows.append((a, b, Q('1.25')-B-c-loss))
        result.append(rows)
    return result


def sweep(groups, lo=-HALF, hi=HALF):
    """Areas indexed by exact sets of satisfied groups of closed half-planes.
    Partition x at every crossing in the square. Midpoint rectangles are exact
    because interval lengths are affine on each open slab.
    """
    cuts = {lo, hi}
    lines = {(Q(0), lo), (Q(0), hi)}
    for rows in groups:
        for a, b, c in rows:
            if b:
                lines.add((-Q(a)/b, Q(c)/b))
            elif a and lo < Q(c)/a < hi:
                cuts.add(Q(c)/a)
    for (s, t), (u, v) in combinations(lines, 2):
        if s != u:
            x = (v-t)/(s-u)
            if lo < x < hi and lo <= s*x+t <= hi:
                cuts.add(x)
    cuts = sorted(cuts)
    areas = [Q(0)]*(1 << len(groups))
    for l, r in zip(cuts, cuts[1:]):
        x = (l+r)/2
        ys = sorted({s*x+t for s, t in lines if lo <= s*x+t <= hi})
        for y, top in zip(ys, ys[1:]):
            mid = (top+y)/2
            k = sum(1 << j for j, rows in enumerate(groups)
                    if all(a*x+b*mid <= c for a, b, c in rows))
            areas[k] += (r-l)*(top-y)
    assert sum(areas) == (hi-lo)**2
    return areas


def has(k, i):
    return bool(k & (1 << (i-1)))


def relaxation(areas, mass, check_primal=False):
    vs = [w(p) for p in A]
    costs, opt = zip(*(min((Qsum(rho(i, v) for i in I if has(k, i))/3, v)
                           for v in vs) for k in range(8)))
    assert costs[7] == 1 and max(costs[:7]) < 1
    remaining = mass
    answer = -C
    for k in sorted(range(8), key=lambda j: costs[j]):
        m = min(remaining, areas[k])
        answer += costs[k]*m
        remaining -= m
    assert remaining == 0
    common = max(0, mass+areas[7]-1)-C
    separate = mass-C-Qsum((1-costs[k])*areas[k] for k in range(7))
    assert answer >= max(common, separate)
    if check_primal:
        r = mass+areas[7]-1
        assert 0 < r <= areas[7]
        # Solve the three equalities in full-cell moment by using the
        # first two camera budgets only, then verify the third exactly.
        f = [Qsum(areas[k]*rho(i, opt[k]) for k in range(7) if has(k, i))
             for i in I]
        wx = (f[0]+r-answer-C)/r
        wy = (f[1]+r-answer-C)/r+wx/2
        p = slope((wx, wy))
        assert allowed(p) and w(p) == (wx, wy)
        assert all(f[i-1]+r*rho(i, w(p)) == C+answer for i in I)
        assert separate == answer
        print("primal p", *p, "max residual", answer)
    return common, separate, answer


def improvements(z, b):
    r = z-b/2
    u, v = (x/2 for x in L)
    # Integrate clamped cross-sectional widths over the positive quadrant.
    cuts = sorted({Q(0), u, *[a for a in (r, r-v) if 0 < a < u]})
    area = Qsum((j-i)*max(0, min(v, r-(i+j)/2)) for i, j in zip(cuts, cuts[1:]))/(u*v)
    return 2*b*r, 2*b*(r-(u+v)/2), area


def witness(z, p, base, central, cams, marks=False, lobes=False, drift=False, dual=False):
    """Push chart tiles through the inverse target matrix. Check face extrema
    by support functions of a chart rectangle and an optical triangle.
    """
    assert abs(z) <= H and allowed(p) and 0 <= base <= 1
    tri = ((Q('-.01'), 0), (Q('.02'), Q('.005')), (Q('.005'), Q('.02')))
    assert all(max(map(abs, pt)) < Q('.025') for pt in tri)
    tiles = []

    def add(center, half, light, offsets):
        for (x, y), offset in zip(corners(center, half/2), offsets):
            c = light+Q(offset)
            assert 0 <= c <= 1
            tiles.append(((x, y), half/2, c-base))

    if central:
        add(Z, Q('.45'), base+(Q('.72')-base)/Q('.81'), ('-.05', '.04', '.03', '-.02'))
    if marks:
        for i in I:
            add(mul(3, D[i]), Q('.10'), base, ('-.024', '.012', '.021', '-.009'))
    for (u, r, _), (v, t, _) in combinations(tiles, 2):
        assert max(abs(a-b) for a, b in zip(u, v)) >= r+t

    def project(u):
        a, b = T
        f, g = p
        x, y = plus(u, mul(z, T))
        X = mul(ONE/(1-a*f-b*g), ((1-b*g)*x+a*g*y, b*f*x+(1-a*f)*y))
        return plus(X, mul(-z-dot(p, X), plus(T, D[i])))

    for i in range(4):
        if i in cams:
            faces = [((1, 0), -HALF, HALF), ((0, 1), -HALF, HALF)] if not i else [
                (R[i], Q('-1.25'), Q('3.25')), (N[i], -1, 1)]
            area = 9 if i else 1
            u0 = project(Z)
            e1 = plus(project((1, 0)), mul(-1, u0))
            e2 = plus(project((0, 1)), mul(-1, u0))
            det = e1[0]*e2[1]-e1[1]*e2[0]
            assert det == rho(i, w(p)) > 0
            components = [(ONE, Z)]
            if lobes and i:
                components = [(Q('.9'), Z), (Q('.1'), (20, 0))]
            value = base
            for mass, shift in components:
                for center, radius, delta in tiles:
                    point = plus(project(center), shift)
                    inside, outside = True, False
                    for n, lo, hi in faces:
                        width = radius*(abs(dot(n, e1))+abs(dot(n, e2)))
                        offsets = [dot(n, pt) for pt in tri]
                        low = dot(n, point)-width+min(offsets)
                        high = dot(n, point)+width+max(offsets)
                        inside &= lo <= low <= high <= hi
                        outside |= high < lo or low > hi
                    assert inside ^ outside
                    if inside:
                        value += mass*delta*det*(2*radius)**2/area
            expected = Q('.0552' if dual else '.072') if i else Q('.72')
            assert value-expected == (Q('.008') if i and drift else 0)
        tri = tuple((-y, x) for x, y in tri)


def worlds():
    p = (Q('.05'), Q('-.05'))
    cams = (0, 1, 2, 3)
    witness(2, p, Q('.072'), True, cams, marks=True)
    witness(2, p, Q('.0552'), True, (0, 2), marks=True, dual=True)
    ws = (Z, (Q('-.2'), 0), (Q('.1'), Q('-.15')), (Q('.1'), Q('.15')))
    count = 0
    for n in (1, 2, 3):
        for sub in combinations(cams, n):
            j = min(set(cams)-set(sub))
            witness(0, slope(ws[j]), 0 if 0 in sub else Q('.072'), 0 in sub, sub)
            count += 1
    assert count == 14
    witness(0, Z, 0, True, cams, lobes=True)
    witness(0, Z, 0, True, cams, drift=True)
    print("physical checks passed: high main and dual, 14 low subsets, tail, drift")


def main():
    assert all(dot(L, tuple(map(abs, plus(d, T)))) < 1 for d in D)
    assert (H+sum(L)*(HALF+B))/(1-dot(L, T))+HALF+2*B < Q('3.25')
    assert (HALF+2*B)*Q('1.5') < 1
    assert all(dot(R[i], D[i]) == 1 and dot(N[i], D[i]) == 0 for i in I)
    assert MC == (Q('.72')-Q('.001')-Q('.001'))/Q('.999')
    assert C == 9*(Q('.072')+Q('.001'))/Q('.999')
    assert Q(1)-Q('.657')/M == Q(61, 718)
    assert improvements(2, Q('.92'))[0] == Q(1771, 625)
    assert improvements(0, Q('.92'))[0] == -Q(529, 625)
    worlds()
    tight = min(rho(2, w(p)) for p in A)
    loose = min(1-dot(plus(T, D[2]), p) for p in A)/max(1-dot(T, p) for p in A)
    dual_C = 9*Q('.0562')/Q('.999')
    assert (tight, loose) == (Q(5, 7), Q(115, 168))
    assert (tight*M-dual_C, loose*M-dual_C) == (Q(509, 77700), -Q(9211, 621600))
    for j in range(3):
        width = Q(j, 50)
        z = Q('.432')+Q('.95')*width
        # Coarse enclosure of all terrain heights in the aperture.
        assert (z+sum(L)*(HALF+B))/(1-dot(T, L))+HALF+2*B-width == Q('1.25')
        rects = [[(-x, -y, HALF-width)] for x, y in R[1:]]
        for i, rows in zip(I, bands(z)):
            for u in corners(Z, HALF):
                a = plus(u, mul(max(0, -HALF+width-dot(u, R[i])), R[i]))
                assert all(dot((x, y), a) <= c for x, y, c in rows)
        bounds = relaxation(sweep(rects), M)
        assert (bounds[0] > 0) == (j < 2) and bounds[1] > 0
        print("strip", z, *bounds, "long area", improvements(z, Q('.92'))[2])
    last = [None]*4
    for j in range(47, 66):
        z = Q(j, 100)
        areas = sweep(bands(z))
        old = relaxation(areas, M, j in (57, 58))
        new = relaxation(areas, MC)[-1]
        margins = (*old, new)
        print("grid", z, *margins)
        for k, value in enumerate(margins):
            if value > 0:
                last[k] = j
    print("last positives in cm", *last)
    assert last == [54, 57, 57, 58]
    for j in (54, 57, 58):
        for b in (Q('.4'), Q('.92')):
            print("gain", j, b, *improvements(Q(j, 100), b))


if __name__ == "__main__":
    main()
