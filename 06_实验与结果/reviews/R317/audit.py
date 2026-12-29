"""R317. Exact matrix and moment checks; independent of any project solver or data."""
from fractions import Fraction as F
from itertools import product
from math import isqrt
import json


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def dot(x, y):
    return sum((a*b for a, b in zip(x, y, strict=True)), F(0))


def transpose(m):
    return tuple(zip(*m, strict=True))


def multiply(*args):
    m = args[0]
    for r in args[1:]:
        m = tuple(tuple(dot(x, y) for y in transpose(r)) for x in m)
    return m


def add(x, y, sign=1):
    return tuple(tuple(a + sign*b for a, b in zip(r, t, strict=True))
                 for r, t in zip(x, y, strict=True))


def diagonal(*v):
    return tuple(tuple(x if i == j else 0 for j in range(len(v))) for i, x in enumerate(v))


def det(x):
    return x[0][0]*x[1][1] - x[0][1]*x[1][0]


def inv(x):
    r = F(1) / det(x)
    return ((x[1][1]*r, -x[0][1]*r), (-x[1][0]*r, x[0][0]*r))


def quad(x, m):
    return dot(x, (dot(r, x) for r in m))


def total(s, b, v, t):
    mat = ((1, 0), (0, 1), b)
    sv = multiply(s, v)
    return add(add(t, multiply(mat, s, transpose(mat))), diagonal(0, 0, sv[0][0]+sv[1][1]))


def observe(model, a, q):
    # Traces and conditional quadratic forms by Cayley-Hamilton in dimension 2.
    s, b, v, t = model
    z = dot(a, q)
    ell = tuple(x + z*w for x, w in zip(a, b, strict=True))
    sv = multiply(s, v)
    h, k = sv[0][0]+sv[1][1], det(sv)
    d = quad(ell, s)
    f = quad(tuple(dot(row, ell) for row in s), v)
    return (d + quad((*a, z), t) + z*z*h,
            12*z**2*f + 6*z**4*(h**2-2*k),
            360*z**4*(h*f-k*d) + 120*z**6*(h**3-3*h*k))


def row(a, z):
    x, y = a
    return [x*x, 2*x*y, y*y, 2*x*z, 2*y*z, z*z]


def reduce_rows(rows):
    mat = [list(map(F, r)) for r in rows]
    pos = 0
    for j in range(6):
        ix = next((i for i in range(pos, len(mat)) if mat[i][j]), None)
        if ix is None:
            continue
        mat[ix], mat[pos] = mat[pos], mat[ix]
        mat[pos] = [x/mat[pos][j] for x in mat[pos]]
        for i, r in enumerate(mat):
            if i != pos and r[j]:
                mat[i] = [x-r[j]*y for x, y in zip(r, mat[pos], strict=True)]
        pos += 1
    check(all(not any(r) for r in mat[pos:]), "inconsistent linear constraints")
    return pos, [r[-1] for r in mat[:pos]]


BASIS = ((1, 0), (0, 1), (1, 1))
EXAMPLE = (((2, F(1, 2)), (F(1, 2), 1)),
           (F(1, 3), F(-1, 4)),
           ((F(1, 4), F(1, 16)), (F(1, 16), F(1, 8))),
           ((F(1, 3), F(1, 30), F(-1, 24)),
            (F(1, 30), F(1, 4), F(1, 12)),
            (-F(1, 24), F(1, 12), F(1, 5))))
ORIGINAL = ((1, 1), (-1, -2), (2, 3))


def equation(model, a, q, k):
    z = dot(a, q)
    return row(a, z) + [observe(model, a, q)[k] / ((1, 12, 360)[k]*z**(2*k))]


def system(views, k):
    rows = []
    for q in views:
        dirs = [a for a in (*BASIS, (1, 2), (1, 3)) if not k or dot(a, q)]
        rows.extend(equation(EXAMPLE, a, q, k) for a in dirs[:3])
    return reduce_rows(rows)


def reconstruct(views):
    ranks, vals = zip(*(system(views, k) for k in range(3)), strict=True)
    if min(ranks) == 6:
        def block(x):
            return ((x[0], x[1]), (x[1], x[2]))

        c, m, n = vals
        mm = block(m)
        b = tuple(dot(r, m[3:5]) for r in inv(mm))
        s = multiply(mm, inv(block(n)), mm)
        v = multiply(inv(s), mm, inv(s))
        cc = ((c[0], c[1], c[3]), (c[1], c[2], c[4]), tuple(c[3:]))
        t = add(cc, total(s, b, v, diagonal(0, 0, 0)), -1)
        check((s, b, v, t) == EXAMPLE, "matrix recovery")
    return list(ranks)


def swapped(r, s):
    return (diagonal(r*r, 1), (F(s, r), 0),
            diagonal(F(1, r*r), 1), diagonal(s*s, 1, r*r))


def weak(r, s, eps):
    return (diagonal(r, s), (0, 0), diagonal(eps/r**2, eps/s**2),
            diagonal(3-r, 3-s, 1-F(3, 2)*eps))


def projected(t, q):
    mat = ((1, 0, q[0]), (0, 1, q[1]))
    return multiply(mat, t, transpose(mat))


def check_swap():
    left, right = swapped(2, 1), swapped(1, 2)
    both = total(*left)
    check(both == total(*right) == ((5, 0, 2), (0, 2, 0), (2, 0, 7)), "common covariance")
    for t in (-1, 0, 1):
        q = (t, 0)
        if t:
            check((2+t)**2 == (1+2*t)**2 and
                  projected(left[3], q) == projected(right[3], q), "reflection")
        for a in BASIS:
            check(observe(left, a, q) == observe(right, a, q), "three marginals")
    t = F(1, 100)
    m, n = (observe(w, (1, 0), (t, 0)) for w in (left, right))
    check((m[1]-n[1], m[2]-n[2]) == (36*t*t*(1-t*t), 1080*t**4*(1-t*t)), "near-normal")
    return [str(x-y) for x, y in zip(m, n, strict=True)]


def check_weak():
    eps = F(1, 1000)
    left, right = weak(1, 2, eps), weak(2, 1, eps)
    for a, q in product(BASIS, ORIGINAL):
        m, n = (observe(w, a, q) for w in (left, right))
        check(m[:2] == n[:2], "same low-order moments")
    m, n = (observe(w, (1, 0), (1, 0)) for w in (left, right))
    check(m[2]-n[2] == 180*eps**2, "distinct sixth")
    return [[str(x) for x in r] for r in (m, n)]


def check_sign(model):
    # q1=e1 and q2=-e1. Check the two possible determinant signs.
    s, b, v, _ = model

    def project(q, slope, matrix):
        h = ((1+q*slope[0], q*slope[1]), (0, 1))
        return multiply(h, matrix, transpose(h))

    j1, j2 = [project(q, b, s) for q in (1, -1)]
    m1, m2 = [project(q, b, multiply(s, v, s)) for q in (1, -1)]
    squared = det(j2)/det(j1)
    det_ratio = F(isqrt(squared.numerator), isqrt(squared.denominator))
    check(det_ratio**2 == squared, "these two examples have rational roots")
    possible = []
    for u in (det_ratio, -det_ratio):
        w = (j2[0][1]-u*j1[0][1])/j1[1][1]
        h = ((u, w), (0, 1))
        check(multiply(h, j1, transpose(h)) == j2, "same deterministic part")
        if multiply(h, m1, transpose(h)) != m2:
            continue
        kx, ky = (1-u)/2, -w/2
        check(kx != 1, "finite center slope")
        slope = kx/(1-kx), ky/(1-kx)
        possible.append([str(x) for x in slope])
    return possible


def main():
    s, b, v, _ = EXAMPLE
    ell = (1+b[0], b[1])
    sv = multiply(s, v)
    check((quad(ell, s), sv[0][0]+sv[1][1], det(sv),
           quad(ell, multiply(sv, s)), quad(ell, multiply(sv, sv, s))) ==
          (F(473, 144), F(11, 16), F(49, 1024), F(1019, 576), F(156167, 147456)),
          "first direction intermediate values")
    first = observe(EXAMPLE, BASIS[0], ORIGINAL[0])
    check(first == (F(199, 45), F(18041, 768), F(104555, 256)), "published numbers")
    ranks = {
        "one": reconstruct(((1, 0),)),
        "two": reconstruct(((1, 0), (-1, 0))),
        "two_plus_zero": reconstruct(((1, 0), (-1, 0), (0, 0))),
        "three_collinear": reconstruct(((1, 0), (-1, 0), (2, 0))),
        "original": reconstruct(ORIGINAL),
    }
    check(list(ranks.values()) == [[3]*3, [5]*3, [6, 5, 5], [6]*3, [6]*3], "ranks")
    simple = swapped(2, 1)
    split = (diagonal(2, 2), (F(1, 2), 0),
             ((F(3, 4), -F(1, 4)), (-F(1, 4), F(3, 4))), diagonal(1, 1, 1))
    signs = [check_sign(m) for m in (simple, split)]
    check(signs == [[["1/2", "0"], ["2", "0"]], [["1/2", "0"]]], "sign branches")
    print(json.dumps(dict(first=[str(x) for x in first], ranks=ranks, slopes=signs,
                          near_normal_difference=check_swap(), weak=check_weak()), indent=2))


if __name__ == "__main__":
    main()
