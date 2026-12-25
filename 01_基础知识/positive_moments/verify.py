"""PT06. Single-process stdlib checks using integers and exact fractions only."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
MS = (*range(1, 13), 16, 32)
ONE = F(1)
ZERO = F(0)


def check(condition, label):
    if not condition:
        raise ArithmeticError(label)


def grid(m):
    return tuple(range(-m, m+2))


def evaluation(roots, x):
    return prod(x-r for r in roots)


def faces(nodes):
    """Test all triples for one-sidedness, without assuming adjacency."""
    out = []
    for triple in combinations(nodes, 3):
        side = 0
        for j in nodes:
            v = evaluation(triple, j)
            if v:
                if side*v < 0:
                    break
                side = 1 if v > 0 else -1
        else:
            out.append((triple, side))
    return out


def coefficients(face, a):
    # Expand the signed root product against raw powers E[j^k].
    (r, s, t), b = face
    c = b*(r+s+t)
    return (-b*r*s*t-c*a, b*(r*s+r*t+s*t+3*a), -c, b)


def value(coeff, x):
    return sum(c*x**i for i, c in enumerate(coeff))


def bernstein(coeff):
    return tuple(sum(coeff[j]*F(comb(i, j), comb(3, j)) for j in range(i+1)) for i in range(4))


def split(poly, u=F(1, 2)):
    """de Casteljau subdivision. Each child is on its own [0,1] parameter."""
    left, right = [], []
    while poly:
        left.append(poly[0])
        right.append(poly[-1])
        poly = [(1-u)*x+u*y for x, y in zip(poly, poly[1:])]
    return left, right[::-1]


def certify(poly, strict=False, depth=0):
    if (min(poly) > 0 if strict else min(poly) >= 0):
        return depth
    check(depth < 72 and min(poly[0], poly[-1]) >= 0, "Bernstein certificate failed")
    return max(certify(part, strict, depth+1) for part in split(poly))


def radical_bounds(m):
    # Outward rational interval for the cube root. No floating exponentiation.
    goal = (m-1)*(m+2)*(2*m+1)//2
    if not goal:
        return ZERO, ZERO
    lo, hi = 0, (m+2)*10**21
    while hi-lo > 1:
        mid = (lo+hi)//2
        if mid**3 <= goal*10**63:
            lo = mid
        else:
            hi = mid
    check(lo**3 <= goal*10**63 < hi**3, "root enclosure")
    return F(lo, 10**21), F(hi, 10**21)


def decimal_floor(x, n=12):
    k = (x.numerator*10**n)//x.denominator
    return f"{k//10**n}.{k%10**n:0{n}d}"


def all_phases(m):
    j = grid(m)
    facets = faces(j)
    check(len(facets) == 4*m, "face count")
    left, right = radical_bounds(m)
    lows = [(m*m+m+1-s*s)/9 for s in (right, left)]
    eps = F(1, 10**12)
    lower, upper = lows[0]-eps, lows[1]+eps
    check(upper-lower < 3*eps, "bracket")
    phase = (left-m+1)/3 if m > 1 else F(1, 10**7)
    check(0 < phase < F(1, 2), "witness phase")
    bad = min(value(coefficients(f, lower), phase) for f in facets)
    too_large = min(value(coefficients(f, m*m+eps), ZERO) for f in facets)
    check(bad < 0 and too_large < 0, "negative dual witnesses")
    limit = 0
    for f in facets:
        limit = max(limit, certify(bernstein(coefficients(f, upper)), strict=m >= 2))
        certify(bernstein(coefficients(f, F(m*m))))
        if m == 1:
            certify(bernstein(coefficients(f, F(1, 3))))
    # For each u the inequalities are affine in a, hence they cover [upper,m^2].
    return dict(m=m, triples=comb(len(j), 3), facets=len(facets),
                analytic_threshold_floor_12=decimal_floor(lows[0]),
                analytic_enclosure=list(map(str, lows)), below=str(lower), above=str(upper),
                below_witness_u=str(phase), below_dual=str(bad), upper_plus_eps_dual=str(too_large),
                subdivisions_max=limit)


def sharp_example():
    # Nonnegative cubic pieces after prepaying eta to EACH node.
    eta, j, a = F(1, 270), grid(2), F(1, 3)
    tight = []
    for f in faces(j):
        roots, side = f
        cost = sum(side*evaluation(roots, x) for x in j)
        coeff = list(coefficients(f, a))
        coeff[0] -= eta*cost
        poly = bernstein(coeff)
        left, rest = split(poly, F(1, 3))
        mid, right = split(rest)
        check(min(left+mid+right) >= 0, "exact all-phase floor")
        for u in (F(1, 3), F(2, 3)):
            if value(coeff, u) == 0:
                tight.append(dict(u=str(u), roots=roots, cost=cost))
    check(len(tight) == 2, "a matching upper bound on the floor")
    return dict(m=2, a=str(a), sharp_floor=str(eta), tight=tight)


def solve(matrix, rhs):
    """Row elimination for exact small systems. Return solution and absolute determinant."""
    n = len(rhs)
    check(len(matrix) == n and all(len(row) == n for row in matrix), "square")
    rows = [list(map(F, row))+[F(b)] for row, b in zip(matrix, rhs, strict=True)]
    det = ONE
    for k in range(n):
        i = next(i for i in range(k, n) if rows[i][k])
        rows[k], rows[i] = rows[i], rows[k]
        pivot = rows[k][k]
        det *= pivot
        rows[k] = [x/pivot for x in rows[k]]
        for i in range(n):
            if i != k and rows[i][k]:
                rows[i] = [x-rows[i][k]*v for x, v in zip(rows[i], rows[k], strict=True)]
    return [r[-1] for r in rows], abs(det)


def weights(m, u, a, floor):
    nodes = grid(m)
    target = (ONE, ZERO, a, ZERO)
    rhs = [t-floor*sum((j-u)**k for j in nodes) for k, t in enumerate(target)]
    for free in combinations(nodes, 4):
        q, _ = solve([[(j-u)**k for j in free] for k in range(4)], rhs)
        if min(q) >= 0:
            w = dict.fromkeys(nodes, floor)
            for j, delta in zip(free, q, strict=True):
                w[j] += delta
            check(tuple(sum(w[j]*(j-u)**k for j in nodes) for k in range(4)) == target,
                  "four moments")
            return w
    raise ArithmeticError("no four-column completion")


ALPHA = tuple((r, d-r) for d in range(4) for r in range(d+1))
T = tuple((r-1, s-1) for r, s in ALPHA)
NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0))
TARGET = [ONE]+[ZERO]*9


def stencil(j):
    x, y = j
    return [(x+i, y+k) for i, k in NEIGHBORS]


def actual(nodes, p, a, project):
    """Build exactly the requested columns, with a full one-step halo."""
    q = project(*p)
    halo = set(nodes).union(*(stencil(j) for j in nodes))
    raw = {}
    for j in halo:
        x, y = project(*j)
        raw[j] = [(x-q[0])**r*(y-q[1])**s for r, s in ALPHA]
    cols = {}
    for j in nodes:
        cols[j] = [v-a/2*(sum(raw[h][k] for h in stencil(j))-4*v)
                   for k, v in enumerate(raw[j])]
    return cols, halo


def linear(cols, w):
    return [sum(w[j]*col[i] for j, col in cols.items()) for i in range(10)]


def repair(cols, w):
    rhs = [t-x for x, t in zip(linear(cols, w), TARGET, strict=True)]
    changes, det = solve(list(zip(*(cols[j] for j in T))), rhs)
    result = dict(w)
    for j, h in zip(T, changes, strict=True):
        result[j] += h
    check(linear(cols, result) == TARGET, "ten projected constraints")
    return min(result.values()), det, max(map(abs, changes))


def in_plane():
    m, a, eta = 2, F(1, 3), F(1, 270)
    p = (F(1, 3), F(2, 5))
    wx, wy = (weights(m, z, a, eta) for z in p)
    w = {(i, j): wx[i]*wy[j] for i, j in product(grid(m), repeat=2)}
    check(min(w.values()) >= eta**2, "product weight")
    base, halo = actual(w, p, a, lambda x, y: (x, y))
    check(len(halo) == 60 and linear(base, w) == TARGET, "halo")
    check(repair(base, w)[1:] == (576, 0), "simplex determinant")
    image, _ = actual(w, p, a, lambda x, y: (2*x-3*y+7, x+4*y-2))
    check(linear(image, w) == TARGET, "affine")
    det = repair(image, w)[1]
    check(det == 576 * 11**10, "affine determinant scale")
    trials = []
    for eps in (F(1, 10**12), F(1, 10**4)):
        nonlinear, _ = actual(w, p, a, lambda x, y: (x+eps*y*y, y))
        delta = max(eps*abs(y*y-p[1]**2) for _, y in halo)
        error = 3*(1+4*a)*(m+2+delta)**2*delta
        limit = eta**2 / (125*(1+3*a)*(1+10*eta**2))
        floor, determinant, correction = repair(nonlinear, w)
        check(floor > 0 and determinant > 0, "strict local certificate")
        observed = max(abs(nonlinear[j][i]-base[j][i]) for j in w for i in range(10))
        check(observed <= error, "entry bound")
        if eps == F(1, 10**12):
            check(error < limit, "uniform sufficient test")
        trials.append(dict(shear=str(eps), delta=str(delta), bound=str(error), limit=str(limit),
                           sufficient=error < limit, minimum=str(floor), max_correction=str(correction),
                           determinant=str(determinant), residual="0"))
    ok = 0
    for lost in set(w).difference(T):
        sub = {j: x for j, x in base.items() if j != lost}
        min_w, _, _ = repair(sub, {j: w[j] for j in sub})
        ok += min_w > 0
    return dict(phase=list(map(str, p)), wx=list(map(str, wx.values())), wy=list(map(str, wy.values())),
                m=m, a=str(a), stencil_points=len(halo), affine_abs_det=str(det), nonlinear=trials,
                one_deletion_outside_simplex=dict(tested=len(w)-len(T), certified_by_this_basis=ok))


def projected_witnesses():
    # Corrected dual F, evaluated by the actual two-dimensional stencil at p=(0,0).
    out = []
    for m, a in ((1, F(1, 3)), (1, ONE), (2, F(4))):
        nodes = list(product(grid(m), repeat=2))
        roots = (-1, 0, 1) if m == 1 else (-m, m, m+1)
        c = coefficients((roots, 1), a)
        check(c[0] == 0, "center dual")
        for h in (F(1, 1000), F(1, 10**6)):
            shifts = ({-1: -h, 1: -h, -2: -10*h, 2: -10*h} if m == 1 else dict.fromkeys(roots, h))
            cols, _ = actual(nodes, (ZERO, ZERO), a, lambda x, y: (x+shifts.get(x, 0), y))
            dual = [sum(c[k]*row[ALPHA.index((k, 0))] for k in range(4)) for row in cols.values()]
            check(min(dual) > 0, "strict separator")
            out.append(dict(m=m, a=str(a), h=str(h), min_dual=str(min(dual))))
    return out


def masks():
    g = list(product(grid(2), repeat=2))
    g.remove((0, 0))
    cols, _ = actual(g, (ZERO, ZERO), F(1, 3), lambda x, y: (x, y))
    dual = [v[ALPHA.index((2, 0))]+v[ALPHA.index((0, 2))] for v in cols.values()]
    check(min(dual) == F(1, 3), "single removed center")
    # Four disjoint residue blocks on J_5^2. Verify at a noninteger phase
    # using UNIT four-neighbor stencils, never a stride-two Laplacian.
    k, r, m, a = 2, 2, 5, F(2)
    p = F(1, 4), F(2, 3)
    groups = {}
    for x, y in product((-1, 0), repeat=2):
        wx = weights(r, (p[0]-x)/k, a/k**2, F(1, 10000))
        wy = weights(r, (p[1]-y)/k, a/k**2, F(1, 10000))
        w = {(x+k*i, y+k*j): wx[i]*wy[j] for i, j in product(grid(r), repeat=2)}
        cols, _ = actual(w, p, a, lambda s, t: (s, t))
        check(min(w.values()) > 0 and linear(cols, w) == TARGET, "stride block moments")
        for j in w:
            check(j not in groups, "overlap")
            groups[j] = 1 << ((x+1)*2+y+1)
    check(set(groups) == set(product(grid(m), repeat=2)), "partition")
    cases = 0
    for mask in combinations(groups, 3):
        bits = groups[mask[0]] | groups[mask[1]] | groups[mask[2]]
        check(bits < 15, "all blocks hit")
        cases += 1
    return dict(one_removed_min_dual=str(min(dual)), blocks=4, m=m, a=str(a), triple_masks=cases)


def run():
    return dict(derivation="493909b63aae41ce70052c19cf517c6b14b8956a",
                all_phases=[all_phases(m) for m in MS], sharp=sharp_example(), plane=in_plane(),
                projected_counterexamples=projected_witnesses(), masks=masks())


if __name__ == "__main__":
    data = run()
    payload = (json.dumps(data, indent=2, sort_keys=True)+"\n").encode()
    file = HERE / "certificates.json"
    if sys.argv[1:] == ["--create"]:
        with file.open("xb") as stream:
            stream.write(payload)
    else:
        check(not sys.argv[1:], "expected --create or no arguments")
    check(file.read_bytes() == payload, "evidence mismatch")
    print("OK", len(data["all_phases"]), "windows;", data["masks"]["triple_masks"], "triple masks")
