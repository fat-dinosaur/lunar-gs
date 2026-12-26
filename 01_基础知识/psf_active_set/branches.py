"""Validated roots at the ends of the active-set branches. Integer scaling: S=10^30."""
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent/"psf_noise_limit"))
from limit import (S, H, C, LARGE, dot, equation, inverse, matrix_norm, transposed,
                   combine, signs, need, candidate_inverse_check)
from fixed import basis, endpoint

# Errors in normalized function values and matrix infinity norms below 10^-24.
TINY = S//10**24
RAD = S//10**17
GROUPS = {(4, 0): 1, (4, 1): 0, (8, 0): 4, (8, 1): 3}


def label(m, h):
    return f"{m}/{'edge' if h else 'frame'}"


def up(x):
    return -((-x)//S)


def slopes(row_a, row_b):
    return [x-y for x, y in zip(row_a, row_b, strict=True)]


def system(r, e, h, k, crossing):
    f, jac, _, _, scores = equation(r, h, k, e)
    if crossing:
        m = len(r)
        g, d = combine(scores[k+1], scores[0], sign=-1)
        f.append(g)
        for j in range(m):
            jac[j].append(-4*S if j >= h+k else 0)
        jac.append(d+[0])
    return f, jac


def solve(m, h, k, e, crossing=False, seed=None):
    r = seed or [j*S+C for j in range(1, m+1)]
    for _ in range(16):
        f, jac = system(r, e, h, k, crossing)
        if max(map(abs, f)) <= TINY:
            return [e, *r]
        step = [dot(row, f)//S for row in inverse(jac)]
        if crossing:
            e -= step.pop()
        r = slopes(r, step)
    raise ArithmeticError("failed to find a root")


def validate_anchor(m, h, k, row, crossing=False):
    need(len(row) == m+1 and all(type(x) is int for x in row))
    e, r = row[0], row[1:]
    need(0 <= e <= LARGE and r[0] > C+H and r[-1] < 11*S)
    need(all(b-a > H for a, b in zip(r, r[1:])))
    f, jac = system(r, e, h, k, crossing)
    aux = inverse(jac)
    need(matrix_norm(aux) <= 1000*S)
    need(candidate_inverse_check(jac, aux) <= TINY*S)
    need(max(map(abs, f)) <= TINY)
    # ||I-B J|| < 0.01 throughout RAD; the center maps within RAD/4.
    need(1000*(64*RAD+TINY)+TINY < S//100)
    need(2000*TINY < RAD//4)
    if crossing:
        need(RAD < e < LARGE-RAD)
    _, _, q, mags, scores = equation(r, h, k, e)
    for i in range(h+1, h+k+1):
        need(100*RAD < q[i][0] < 4*e-100*RAD)
    for i in range(k+1+int(crossing), len(scores)):
        need(scores[i][0] > scores[0][0]+100*RAD)
    need(min(x[0] for x in mags) > 100*RAD)
    return scores[0][0]


def vec_mul(mat, x):
    return [dot(row, x)//S for row in mat]


def around(x, radius, digits=14):
    return [endpoint(x-radius, False, digits), endpoint(x+radius, True, digits)]


def event(m, h, k, x):
    e, r = x[0], x[1:]
    a0 = validate_anchor(m, h, k, x, True)
    out = {"epsilon": around(e, RAD), "value": around(a0, 40*RAD)}
    vals = []
    for branch in (k, k+1):
        _, jac, _, _, scores = equation(r, h, branch, e)
        inv = inverse(jac)
        jt, bt = transposed(jac), transposed(inv)
        need(candidate_inverse_check(jt, bt) <= TINY*S)
        b = [-v for v in vec_mul(bt, scores[0][1])]
        size = max(map(abs, b))
        residual = max(abs(dot(row, b)+S*v) for row, v in zip(jt, scores[0][1], strict=True))
        norm = matrix_norm(bt)
        need(norm < 100*S)
        err = 1+(2*norm*(residual+(64*RAD+TINY)*(S+size)))//(S*S)
        tail = b[h+branch:]
        vals.append((2*S-4*sum(tail), 4*len(tail)*err))
    left, el = vals[0]
    right, er = vals[1]
    need(left-el > right+er > 2*S)
    out.update({"left": around(left, el, 10), "right": around(right, er, 10),
                "drop": around(left-right, el+er, 10)})
    return out
