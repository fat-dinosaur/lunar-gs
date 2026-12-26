"""Exact pointwise universal source coverage, for small source bundles."""
from fractions import Fraction as Q
from itertools import combinations, product

from area import dot, exact, evaluate, minus, model, q, row, times


def core(t, source, L, zlo, zhi):
    """Return half-planes ((a,b),c) imposing ax+by <= c in the target window."""
    planes = {}
    d = minus(source.s, t.s)
    for a, b, lo, hi in source.rows:
        for n, bound in (((a, b), hi), ((-a, -b), -lo)):
            D = dot(n, d)
            z = zlo if D >= 0 else zhi
            pad = source.pad*sum(map(abs, n))
            for p in product(*[(-v, v) for v in L]):
                scale = D/(1-dot(t.s, p))
                normal = minus(n, times(scale, p))
                c = bound+scale*z-pad-t.pad*sum(map(abs, normal))
                planes[normal] = min(c, planes.get(normal, c))
    return tuple(sorted(planes.items()))


def clip(poly, n, c):
    if not poly:
        return []
    out = []
    x = poly[-1]
    a = dot(n, x)-c
    for y in poly:
        b = dot(n, y)-c
        if a*b < 0:
            out.append(tuple((a*j-b*i)/(a-b) for i, j in zip(x, y)))
        if b <= 0:
            out.append(y)
        x, a = y, b
    return out


def volume(poly):
    if not poly:
        return Q(0)
    # Fan triangulation for convex polygons in counterclockwise order.
    x, y = poly[0]
    return sum(((u-x)*(t-y)-(v-y)*(s-x) for (u, v), (s, t)
                in zip(poly[1:], poly[2:])), Q(0))/2


def intersections(A, planes):
    """Invert the subset sums of intersection areas. No discretized ground grid."""
    k = len(planes)
    if not 1 <= k <= 6:
        raise ValueError("use one to six sources per polygon certificate")
    l, r, b, t = A
    polygons = {(): [(l, b), (r, b), (r, t), (l, t)]}
    for m in range(1, k+1):
        for ids in combinations(range(k), m):
            shape = polygons[ids[:-1]]
            for n, c in planes[ids[-1]]:
                shape = clip(shape, n, c)
                if not shape:
                    break
            polygons[ids] = shape
    masses = {}
    for group in reversed(polygons):
        x = volume(polygons[group])-sum(v for ids, v in masses.items() if set(group) < set(ids))
        if x < 0:
            raise ArithmeticError("negative subset area")
        if x:
            masses[group] = x
    return masses, [polygons[(i,)] for i in range(k)]


def screen(spec, upper, weights):
    H, L, t, sources, A = model(spec)
    upper = q(upper)
    weights = row(weights, len(sources))
    if not -H <= upper <= H or min(weights) < 0 or sum(weights) != 1:
        raise ValueError("invalid weights or band")
    cells, polygons = intersections(A, [core(t, i, L, -H, upper) for i in sources])
    proof = dict(upper=upper, weights=weights, polygons=polygons)
    return exact(evaluate(L, t, sources, weights, proof, cells))
