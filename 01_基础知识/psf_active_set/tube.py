"""Interval continuation for the complete closed budget segments, including both ends."""
from branches import (S, H, C, TINY, RAD, signs, basis, need, dot, inverse,
                      transposed, candidate_inverse_check, equation, matrix_norm, vec_mul,
                      slopes, up)


def hessians(r, h, k):
    """Diagonals only. Every moment separates across the right-hand knots."""
    def second(t):
        return [2*signs(j)*(basis(x-t, S)[1]+basis(H-x-t, S)[1])
                for j, x in enumerate(r, 1)]

    q2, t2 = [], []
    for i in range(len(r)+1):
        a, b = second(i*S), second(i*S+H)
        t2.append([-signs(i)*x for x in b])
        q2.append([signs(i)*(u+v) for u, v in zip(a, b, strict=True)])
    a2 = [[(u+v)//2 for u, v in zip(a, b, strict=True)] for a, b in zip(t2, t2[1:])] if h else t2
    g2 = [slopes(row, a2[0]) for row in a2]
    f2 = [g2[j-h] if h < j <= h+k else q2[j] for j in range(1, len(r)+1)]
    return q2, t2, a2, g2, f2


def variation(second, d):
    return [up((abs(x)+8*w)*w)+TINY for x, w in zip(second, d, strict=True)]


def absprod(matrix, vector):
    return [up(sum(abs(a)*b for a, b in zip(row, vector, strict=True))) for row in matrix]


def operator_bound(mat, dmat):
    cols = transposed(dmat)
    return [[v+TINY for v in absprod(cols, list(map(abs, row)))] for row in mat]


def add(a, b):
    return [u+v for u, v in zip(a, b, strict=True)]


def linear_box(mat, pre, op, dmat, rhs, rhs_change):
    """Component bounds for a parametric linear system, verified inverse preconditioner."""
    x = vec_mul(pre, rhs)
    residue = [up(abs(dot(row, x)-S*w)) for row, w in zip(mat, rhs, strict=True)]
    error = absprod(pre, add(add(residue, rhs_change), absprod(dmat, list(map(abs, x)))))
    need(2*matrix_norm(op) < S)
    width = [2*max(error)]*len(rhs)
    for _ in range(8):
        width = add(error, absprod(op, width))
    return x, width


def directional(row, second, d, p, dp):
    v = dot(row, p)//S
    err = up(dot(list(map(abs, row)), dp))
    err += up(dot(variation(second, d), add(list(map(abs, p)), dp)))+1
    return v-err, v+err


def lower(row, d):
    val, grad = row
    return val-up(dot(add(list(map(abs, grad)), [8*max(d)]*len(d)), d))-TINY


def cell(m, h, k, left, right):
    """May fail if a segment is too wide. No numerical tolerance rescues a failure."""
    a, b = left[0], right[0]
    need(a+2*RAD < b and len(left) == len(right) == m+1)
    c = [(x+y)//2 for x, y in zip(left[1:], right[1:], strict=True)]
    d = [3*abs(x-y)//5+20*RAD for x, y in zip(left[1:], right[1:], strict=True)]
    need(c[0]-d[0] > C and c[-1]+d[-1] < 11*S and max(d) < S//20)
    need(all(c[j]-d[j] > c[j-1]+d[j-1] for j in range(1, m)))
    f, jac, q, t, scores = equation(c, h, k, 0)
    q2, _, a2, g2, f2 = hessians(c, h, k)
    aux = inverse(jac)
    jt, bt = transposed(jac), transposed(aux)
    need(max(candidate_inverse_check(jac, aux), candidate_inverse_check(jt, bt)) <= TINY*S)
    dj = [variation(row, d) for row in f2]
    djt = transposed(dj)
    op, opt = operator_bound(aux, dj), operator_bound(bt, djt)
    need(2*max(matrix_norm(op), matrix_norm(opt)) < S)
    # For each parameter the fixed-point map carries the whole box into itself.
    leak = absprod(op, d)
    for e in (a-RAD, b+RAD):
        v = [w-(4*e if j >= h+k else 0) for j, w in enumerate(f)]
        need(all(up(abs(dot(row, v))+sum(map(abs, row))*TINY)+l < w
                 for row, l, w in zip(aux, leak, d, strict=True)))
    p, dp = linear_box(jac, aux, op, dj,
                       [4*S if j >= h+k else 0 for j in range(m)], [0]*m)
    # Every released moment increases, but more slowly than its former upper bound.
    released = [directional(q[j][1], q2[j], d, p, dp) for j in range(h+1, h+k+1)]
    need(all(0 < lo <= hi < 4*S for lo, hi in released))
    # Every inactive gap decreases. Its value at the right end settles its sign.
    closing = [directional(slopes(scores[j][1], scores[0][1]), g2[j], d, p, dp)
               for j in range(k+1, len(scores))]
    need(all(hi < 0 for _, hi in closing))
    beta, err = linear_box(jt, bt, opt, djt,
                           [-x for x in scores[0][1]], variation(a2[0], d))
    lo, hi = slopes(beta, err), add(beta, err)
    alpha = [S-sum(hi[h:h+k])]+lo[h:h+k]
    need(min(alpha) > 0)
    if h:
        need(0 < lo[0] and 2*hi[0] < sum(alpha[:2]))
    need(all(v < 0 for v in hi[h+k:]))
    need(2*S-4*sum(lo[h+k:]) < 4*S)
    # Absolute level only fixes the sign of the support integral. Directional
    # competitors are eliminated separately by feasibility at the end budgets.
    need(min(lower(row, d) for row in t) > 0)
    need(lower(scores[0], d) > up((b+RAD)*(-4*sum(lo[h+k:]))))
    return {"closing": min(-hi for _, hi in closing),
            "released": min((min(x, 4*S-y) for x, y in released), default=4*S),
            "alpha": min(alpha), "lambda": -max(hi[h+k:])}
