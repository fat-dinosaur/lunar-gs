"""Exact PT07 certificate checker. Standard library only. No data files read."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, factorial, prod

A = F(9, 16)
MU = (1, 0, A, 0, 3 * A**2, 0)
# Rows k=0,1,2. The last three rows are index reflections.
ROWS = {
    2: [(2048, [33, 444, 1094, 444, 33, 0]),
        (153600, [636, 21855, 81260, 45930, 3840, 79]),
        (153600, [317, 12010, 74230, 60160, 6725, 158])],
    3: [(215040, [259, 1948, 50283, 110245, 49765, 2466, 37, 37]),
        (1075200, [742, 185, 163005, 556755, 328940, 25203, 185, 185]),
        (1075200, [189, 1270, 85795, 518605, 420255, 48716, 185, 185])],
    4: [(27095040, [9048, 42721, 1624, 7081711, 12829936,
                    7071967, 1624, 53161, 1624, 1624]),
        (9676800, [1602, 1651, 580, 1489990, 4975570, 2980423, 225244, 580, 580, 580]),
        (9676800, [951, 580, 580, 808120, 4622455, 3806164, 436210, 580, 580, 580])],
}
FLOOR = {2: F(0), 3: F(37, 215040), 4: F(29, 483840)}


def evaluate(coeff, x):
    return sum(c * x**i for i, c in enumerate(coeff))


def gauss(coeff):
    """Monomial coefficients of E[P(u+N)], with N of mean zero and variance A."""
    return [sum(comb(j, i) * coeff[j] * MU[j-i] for j in range(i, len(coeff)))
            for i in range(len(coeff))]


def bernstein(coeff, lo, hi):
    # Convert polynomial on [lo, hi] to the degree-five Bernstein basis.
    local = [(hi-lo)**i * sum(comb(j, i)*coeff[j]*lo**(j-i) for j in range(i, 6))
             for i in range(6)]
    return [sum(local[i]*F(comb(k, i), comb(5, i)) for i in range(k+1))
            for k in range(6)]


def facets(nodes, lo, hi):
    # Test all root sets independently of the adjacent-pair classification.
    for roots in combinations(nodes, 5):
        poly = [F(1)]
        for r in roots:
            poly = [x-r*y for x, y in zip([0]+poly, poly+[0])]
        values = [evaluate(poly, j) for j in nodes]
        if min(values) < 0 < max(values):
            continue
        denom = sum(values)
        assert denom and all(v/denom >= 0 for v in values)
        coeff = [v/denom for v in gauss(poly)]
        yield roots, coeff, bernstein(coeff, lo, hi)


def check_rows(m):
    nodes = range(-m, m+2)
    rows = [[F(n, d) for n in nums] for d, nums in ROWS[m]]
    rows += [row[::-1] for row in reversed(rows)]
    assert min(map(min, rows)) == FLOOR[m]
    for k, row in enumerate(rows):
        assert len(row) == len(nodes)
        for r in range(6):
            # Direct raw moment at each Bernstein control index, not a phase sample.
            goal = sum(comb(r, i)*MU[r-i]*F(comb(k, i), comb(5, i))
                       for i in range(min(k, r)+1))
            assert sum(w*j**r for w, j in zip(row, nodes)) == goal
    if m == 2:
        assert [(k, j) for k, row in enumerate(rows) for j, w in zip(nodes, row)
                if w == 0] == [(0, 3), (5, -2)]
    return rows


def isolate(m, coeff, scale):
    # coeff = N_m / (256 S_m). N'_m is strictly increasing on [0,1].
    n = [99*(m-2), 783-352*m, 608*(m-2), 1184-512*m, 256*(m-2), 256]
    assert coeff == [F(v, 256*scale) for v in n]
    assert (6*n[3])**2 < 4*(12*n[4])*(2*n[2])
    d = [i*n[i] for i in range(1, 6)]
    lo, hi = F(0), F(1, 2)
    assert evaluate(d, lo) < 0 < evaluate(d, hi)
    for _ in range(72):
        mid = (lo+hi)/2
        if evaluate(d, mid) < 0:
            lo = mid
        else:
            hi = mid
    # On [0,1], sum i*abs(c_i) bounds the absolute first derivative.
    value = evaluate(coeff, lo)
    lower = value - (hi-lo)*sum(i*abs(c) for i, c in enumerate(coeff))
    assert FLOOR[m] < lower <= value
    for label, left, right in [('phase', lo, hi), ('optimum', lower, value)]:
        mult = 10**16
        k = left * mult // 1
        assert right * mult < k+1
        print(f'  {label} in [{k}, {k+1}] / 10^16')


def window_checks():
    for m in (2, 3, 4):
        check_rows(m)
        rows = list(facets(range(-m, m+2), F(0), F(1)))
        assert len(rows) == (6, 20, 42)[m-2]
        floor = min(min(b) for _, _, b in rows)
        assert floor == FLOOR[m]
        print(f'J{m}: facets={len(rows)}, Bernstein floor={floor}, 36 identities OK')
        if m == 2:
            continue
        roots = (-m, -1, 0, 1, 2)
        mirror = tuple(1-j for j in reversed(roots))
        other = min(min(b) for key, _, b in rows if key not in (roots, mirror))
        assert other == {3: F(33, 57344), 4: F(11, 54272)}[m]
        coeff = next(p for key, p, _ in rows if key == roots)
        assert evaluate(coeff, F(1, 3)) < other
        scale = sum(prod(j-z for z in roots) for j in range(-m, m+2))
        assert scale == {3: 1008, 4: 4536}[m]
        print(f'  other faces >= {other}, witness at 1/3 = {evaluate(coeff, F(1, 3))}')
        isolate(m, coeff, scale)
        for lo, hi in [(F(-1, 2), F(1, 2)), (F(0), F(1))]:
            odd = list(facets(range(-m, m+1), lo, hi))
            assert len(odd) == {3: 12, 4: 30}[m]
            bound = min(min(b) for _, _, b in odd)
            if lo < 0:
                assert bound == {3: F(9, 28672), 4: F(7, 73728)}[m]
                assert min(min(b[0], b[-1]) for _, _, b in odd) == bound
            else:
                assert bound == {3: F(0), 4: F(37, 829440)}[m]
                if m == 3:
                    assert all(min(b[:-1]) > 0 for _, _, b in odd)
            print(f'  odd {2*m+1} on [{lo},{hi}]: {len(odd)} faces, floor={bound}')
    assert gauss([0, 4, 0, -5, 0, 1]) == [0, F(79, 256), 0, F(5, 8), 0, 1]
    assert 3*A**2-A == F(99, 256)


def stencil():
    # Expand the proposed discrete inverse using polynomial products of shifts.
    op = {(0, 0): F(1)}
    dx = {(-1, 0): 1, (0, 0): -2, (1, 0): 1}
    dy = {(j, i): c for (i, j), c in dx.items()}
    for ax in (dx, dy):
        for shift, c in ax.items():
            op[shift] = op.get(shift, F(0)) - A*c/2
        for other in (dx, dy):
            factor = A**2/8 + (A/24 if ax == other else 0)
            for (i, j), (r, s) in product(ax, other):
                key = (i+r, j+s)
                op[key] = op.get(key, F(0)) + factor*ax[i, j]*other[r, s]
    assert len(op) == 13 and sum(op.values()) == 1
    assert sum(map(abs, op.values())) == 1 + 4*A + 4*A/3 + 8*A**2
    for i in range(6):
        for j in range(6-i):
            # E[L5(x^i y^j)(x+N1,y+N2)] at zero. All translates follow by binomial expansion.
            fx, fy = gauss([0]*i+[1]), gauss([0]*j+[1])
            value = sum(c*evaluate(fx, x)*evaluate(fy, y) for (x, y), c in op.items())
            assert value == int(i+j == 0)
    return op


def det(mat):
    mat = [row[:] for row in mat]
    out = F(1)
    for i, row in enumerate(mat):
        p = next(k for k in range(i, len(mat)) if mat[k][i])
        if i != p:
            mat[p], mat[i] = row, mat[p]
            out = -out
        pivot = mat[i]
        out *= pivot[i]
        for tail in mat[i+1:]:
            factor = tail[i]/pivot[i]
            for j in range(i, len(mat)):
                tail[j] -= factor*pivot[j]
    return out


def boundary_check(op):
    # One external coordinate moves. The projected test F is the smoothed odd polynomial.
    poly = gauss([0, 4, 0, -5, 0, 1])
    for eps in (F(0), F(1, 10**6)):
        output = []
        for j in range(-2, 4):
            value = sum(c * evaluate(poly, F(j+dx) + (eps if j+dx == -4 else 0))
                        for (dx, _), c in op.items())
            output.append(value)
        assert (output[0] > 0 if eps else output[0] == 0)
        assert output[1:] == [0, 0, 0, 0, 120]
    print('J2 boundary test at displacements 0 and 1/1000000 OK')


def plane_checks():
    op = stencil()
    boundary_check(op)
    indices = [(r, s) for r in range(6) for s in range(6-r)]
    assert len(indices) == 21
    d0 = prod(factorial(r)*factorial(s) for r, s in indices)
    growth = (1, 4, 6, 4, 2, F(6, 5))
    assert max(growth[r]*growth[s]*comb(7-r-s, 2) for r, s in indices) == 160
    for a, b, c, d in ((1, 0, 0, 1), (2, -3, 1, 4), (0, 1, 1, 0)):
        mat = []
        for r, s in indices:
            x, y = r-2-F(1, 3), s-2-F(2, 5)
            points = [(a*(x+u)+b*(y+v), c*(x+u)+d*(y+v), coef)
                      for (u, v), coef in op.items()]
            mat.append([sum(coef*z**i*t**j for z, t, coef in points) for i, j in indices])
        assert abs(det(mat)) == d0*abs(a*d-b*c)**35
    print(f'L5: 13 shifts, norm={sum(map(abs, op.values()))}, 21 moments OK')
    print(f'Affine minors: |base determinant|={d0}, factors 1, 11^35, 1 OK')


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    window_checks()
    plane_checks()
