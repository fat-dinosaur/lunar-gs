"""R058. Sharp L-infinity distance for the two-row challenge and the joint radius."""
from fractions import Fraction as Q
from functools import cache
import json
from pathlib import Path
import sys

# Earlier independent integer Gaussian quadrature, no psf_plane implementation.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"01_基础知识"/"psf_optimum"))
from fixed import S, basis, candidate_inverse_check, dot, endpoint, inverse, need

V = 4*basis(S//2, S)[2]-2*S
R = S//10**17
TINY = S//10**24
PATTERNS = {
    4: ([.78, 1.61, 2.47, 3.32, 4.15, 5.06],
        [0, 2, 3, 4, 6, 7, 8], [4, 8]),
    8: ([.76, 1.58, 2.42, 3.22, 3.98, 4.76, 5.59, 6.45, 7.29, 8.11, 9.03],
        [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 16], [6, 12, 16]),
}


def lower(x, n=14):
    return endpoint(x, False, n)


def enclose(x, r=R):
    return [lower(x-r), endpoint(x+r, True, 14)]


def sign(j):
    return -1 if j % 2 else 1


@cache
def target(j):
    x = Q(229, 100)*((j+1)//2)
    a = val = x
    for i in range(1, 80):
        a *= -x*x/(2*i*(2*i+1))
        val += a
    need(abs(a) < Q(1, 10**40))
    return round(S*val*Q(".00445"))


def values(r, j):
    x = (2*j+1)*S//4
    # Odd field, initially -1 on the right. Tail sign from the number of jumps.
    dy = 0
    row = []
    for i, t in enumerate(r):
        k1, _, f1 = basis(t-x, S)
        k2, _, f2 = basis(t+x, S)
        dy += sign(i)*(f1-f2)
        row.append(V*sign(i)*(k2-k1)//(2*S))
    p0 = 2*basis(x, S)[2]-S
    theta = -p0-2*dy
    # Integral over [0,t] is F(t-x)-F(t+x)+p0.
    return V*theta//(4*S)-target(j), row


def residual(x, active, scale):
    f, jac = [], []
    for i, j in enumerate(active):
        e, row = values(x[:-1], j)
        c = sign(i)*scale[i]
        f.append(e-c*x[-1])
        jac.append(row+[-c*S])
    return f, jac


def norm(a):
    return max(sum(map(abs, row)) for row in a)


def solve(m, joint):
    seed, active, weak = PATTERNS[m]
    scale = [1 if j == 0 or not joint else 0 if j in weak else 2 for j in active]
    x = [round(S*Q(str(t))) for t in seed]+[S//3000]
    for _ in range(15):
        f, jac = residual(x, active, scale)
        if max(map(abs, f)) < TINY:
            break
        step = [dot(row, f)//S for row in inverse(jac)]
        x = [a-b for a, b in zip(x, step, strict=True)]
    f, jac = residual(x, active, scale)
    need(max(map(abs, f)) < TINY and x[-1] > R)
    r = x[:-1]
    need(0 < r[0]-R and all(t-u > 2*R for t, u in zip(r[1:], r)) and r[-1] < 11*S)
    aux = inverse(jac)
    need(norm(aux) < 100000*S and candidate_inverse_check(jac, aux) <= TINY*S)
    # Residual perturbation ≤1e-24; derivative change in box ≤ 32R.
    need(norm(aux)*(32*R+TINY)*100 < S*S)
    need(norm(aux)*2*TINY*4 < R*S)
    # Last row of the inverse, negated, is the vector of signed active multipliers.
    transpose = list(zip(*jac, strict=True))
    at = list(zip(*aux, strict=True))
    need(norm(at) < 100000*S and candidate_inverse_check(transpose, at) <= TINY*S)
    coeff = [-sign(i)*a for i, a in enumerate(aux[-1])]
    need(1 < min(coeff) and max(coeff) < 2*S)
    err = 2*norm(at)*(TINY+2*(32*R+TINY))//S+1
    need(min(coeff) > err)
    lookup = {j: i for i, j in enumerate(active)}
    e = [values(r, j)[0] for j in range(2*m+1)]
    # All active equalities, including a possible zero, hold at the exact root.
    for j in range(1, len(e)):
        if j not in lookup:
            need(abs(e[j])+100*R < (2 if joint else 1)*x[-1])
    if joint:
        for j in range(1, len(e), 2):
            if j in lookup and j+1 in lookup:
                u, v = lookup[j], lookup[j+1]
                if scale[u] == 0:
                    u, v = v, u
                need(scale[u] == 2 and scale[v] == 0 and coeff[u]-coeff[v] > 2*err)
            else:
                need(abs(e[j]-e[j+1])+100*R < 2*x[-1])
    return {"distance": enclose(x[-1]), "active": active, "absolute_target_multiples": scale,
            "knot_centers_x1e30": r, "radius": "1e-17",
            "primal_inverse_norm_upper": endpoint(norm(aux), True, 2),
            "dual_inverse_norm_upper": endpoint(norm(at), True, 2),
            "minimum_multiplier_lower": lower(min(coeff)-err, 7)}


if __name__ == "__main__":
    print(json.dumps({f"{m}/{'joint' if joint else 'model'}": solve(m, joint)
                      for m in (4, 8) for joint in (False, True)}, indent=2))
