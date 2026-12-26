"""Construct and independently enclose the active equations and dual weights."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

from barriers import aligned_bound, alternation
from fixed import S, candidate_inverse_check, dot, endpoint, inverse, need
from optimum import signs, step

H, C = S//2, S//4
SMALL, LARGE = S//2**28, S//2**10
UNIFORM = S//2**26
TINY = S//10**24
ZERO = S//10**18
PARAM = 4*S//10**7
DIR = Path(__file__).parent


def active(m, edge, eps):
    # k+1 central nonnegative indices share the minimum; other side by reflection.
    return {(4, 0): 1, (8, 0): 4, (4, 1): 0, (8, 1): 3}[m, edge] if eps == LARGE else 0


def mirrored_step(r, i):
    roots = [H-x for x in reversed(r)]+[C]+r
    val, row = step(roots, len(r), i, S)
    m = len(r)
    return val, [row[m+j]-row[m-j] for j in range(1, m+1)]


def combine(left, right, denominator=1, sign=1):
    a, da = left
    b, db = right
    return ((a+sign*b)//denominator,
            [(u+sign*v)//denominator for u, v in zip(da, db, strict=True)])


def equation(r, edge, k, eps):
    m = len(r)
    moments, magnitude = [], []
    for i in range(m+1):
        a, da = mirrored_step(r, i*S)
        b, db = mirrored_step(r, i*S+H)
        s = signs(i)
        moments.append((s*(a+b), [s*(u+v) for u, v in zip(da, db, strict=True)]))
        magnitude.append((2*eps-s*b, [-s*v for v in db]))
    score = ([combine(a, b, 2) for a, b in zip(magnitude, magnitude[1:])]
             if edge else magnitude)
    f, jac = [], []
    for j in range(1, m+1):
        if edge < j <= edge+k:
            val, row = combine(score[j-edge], score[0], sign=-1)
        else:
            val, row = moments[j]
            if j > edge+k:
                val -= 4*eps
        f.append(val)
        jac.append(row)
    return f, jac, moments, magnitude, score


def discover(m, edge, k, eps):
    r = [j*S+C for j in range(1, m+1)]
    for _ in range(16):
        f, jac, *_ = equation(r, edge, k, eps)
        if max(map(abs, f)) < TINY//10:
            return r
        r = [x-dot(row, f)//S for row, x in zip(inverse(jac), r, strict=True)]
    raise ArithmeticError("candidate not found")


def transposed(a):
    return [list(column) for column in zip(*a, strict=True)]


def matrix_norm(a):
    return max(sum(map(abs, row)) for row in a)


def interval(x, err):
    return [endpoint(x-err, digits=12), endpoint(x+err, True, 12)]


def ceiling(q):
    return -((-q.numerator)//q.denominator)


def check(m, edge, k, eps, r, same, uniform=False):
    """Verify root boxes and tightness. No optimizer, floating point or iteration log."""
    need(m in (4, 8) and edge in (0, 1) and 0 <= k <= m-edge-1 and 0 <= eps <= LARGE)
    need(len(r) == m and all(type(x) is int for x in r))
    need(r[0]-C > H and all(b-a > H for a, b in zip(r, r[1:])) and r[-1] < 11*S)
    radius, dt = (PARAM, UNIFORM) if uniform else (ZERO, 0)
    need(not uniform or (eps == k == 0))
    f, jac, moments, magnitude, score = equation(r, edge, k, eps)
    aux = inverse(jac)
    jt, bt = transposed(jac), transposed(aux)
    norm = max(matrix_norm(aux), matrix_norm(bt))
    need(norm < (4 if uniform else 1000)*S)
    need(max(candidate_inverse_check(a, b) for a, b in ((jac, aux), (jt, bt)))
         < TINY*S)
    change = 64*radius+TINY
    need(norm*change*100 < S*S)
    need(norm*(max(map(abs, f))+TINY+4*dt)*4 < 3*radius*S)
    # Pointwise evaluation errors plus variation throughout the box.
    magerr, qerr = 32*radius+TINY+2*dt, 64*radius+TINY
    a0, gradient = score[0]
    need(min(v for v, _ in magnitude) > magerr)
    need(a0-magerr > S*34//1000)
    if edge:
        u, c = same
        need(a0-magerr > u*S+c*(eps+dt))
    for j in range(k+1, len(score)):
        need(score[j][0]-a0 > 2*magerr)
    for j in range(edge+1, edge+k+1):
        need(qerr < moments[j][0] < 4*eps-qerr)
    # b solves J^T b = -gradient. Use the residual to bound its true value.
    b = [-dot(row, gradient)//S for row in bt]
    size = max(map(abs, b))
    residual = max(abs(dot(row, b)+S*v) for row, v in zip(jt, gradient, strict=True))
    # ||true J^{-T}|| <= 2 ||bt||; at the box center the candidate residual is exact.
    err = ceiling(Q(2*norm*(residual+change*(S+size)), S*S))
    need(err < S//1000)
    # multipliers corresponding to the tied scores, all other entries act on moments.
    alpha = [S-sum(b[edge:edge+k])]+b[edge:edge+k]
    need(alpha[0] > k*err and all(x > err for x in alpha[1:]))
    if edge:
        # Effective weight on T_1 is (alpha_0+alpha_1)/2.
        need(err < b[0] and 2*(b[0]+err) < sum(alpha[:2])-(k+1)*err)
    tail = b[edge+k:]
    need(all(v < -err for v in tail))
    # Positive integral of the support residual fixes its global sign.
    need(a0-magerr > 2*(eps+dt)+ceiling(Q(4*(eps+dt)*sum(err-v for v in tail), S)))
    derivative = 2*S-4*sum(tail)
    return {"k": k, "value": interval(a0, magerr),
            "slope": interval(derivative, 4*len(tail)*err),
            "constraints": [interval(v, qerr) for v, _ in moments[edge+1:edge+k+1]],
            "dual": [interval(x, err) for x in b],
            "magnitudes": [interval(v, magerr) for v, _ in magnitude]}


def cases():
    for m in (4, 8):
        for edge in (0, 1):
            for exponent, eps in (("0", 0), ("2^-28", SMALL), ("2^-10", LARGE)):
                yield f"{m}/{'edge' if edge else 'frame'}/{exponent}", (m, edge, active(m, edge, eps), eps)


def verify(roots):
    alternation()
    need(set(roots) == {name for name, _ in cases()})
    same = {m: aligned_bound(m) for m in (4, 8)}
    result = {}
    for name, (m, edge, k, eps) in cases():
        row = check(m, edge, k, eps, roots[name], same[m])
        if eps == 0:
            check(m, edge, k, eps, roots[name], same[m], uniform=True)
            row["epsilon_interval"] = "[0, 2^-26]"
        result[name] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    if args.search:
        candidates = {name: discover(*args) for name, args in cases()}
        verify(candidates)
        print(json.dumps(candidates, indent=2))
    else:
        roots = json.loads((DIR/"roots.json").read_text(encoding="utf-8"))
        print(json.dumps(verify(roots), indent=2))
