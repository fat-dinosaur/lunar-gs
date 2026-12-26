"""E021. Integer certificates for the optimal full-window minimum step of Z."""
from fractions import Fraction as Q
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"psf_optimum"))
from fixed import S, basis, candidate_inverse_check, dot, endpoint, inverse, need

ETA = S//10**24
ROOT_RAD = S//10**17
SEED = {4: [837, 1443, 2659, 3008, 106],
        8: [839, 1561, 2668, 3274, 4642, 5057, 6633, 6842, 58]}


def norm(matrix):
    return max(sum(map(abs, row)) for row in matrix)


def enclosure(v, err, digits=14):
    return [endpoint(v-err, False, digits), endpoint(v+err, True, digits)]


def system(rt, eps):
    out, jac = [], []
    m = len(rt)-1
    for i in range(m+1):
        x = (2*i+1)*S//2
        B = 2*basis(x, S)[2]-S
        row = []
        for k, t in enumerate(rt[:-1]):
            a, _, f = basis(t-x, S)
            b, _, g = basis(t+x, S)
            d = 2*(-1)**k
            B += d*(f-g)
            row.append(d*(a-b))
        out.append(B-(2*i+1)*rt[-1]+(round(eps*16*S/5) if i == m else 0))
        jac.append(row+[-(2*i+1)*S])
    return out, jac


def center(m, eps):
    rt = [k*S//1000 for k in SEED[m]]
    for _ in range(12):
        f, jac = system(rt, eps)
        aux = inverse(jac)
        if max(map(abs, f)) < ETA:
            return rt, jac, aux
        rt = [x-dot(row, f)//S for x, row in zip(rt, aux, strict=True)]
    raise ArithmeticError("center search")


def check(m, eps, half=Q(), radius=ROOT_RAD):
    rt, jac, aux = center(m, eps)
    need(min(b-a for a, b in zip([0]+rt[:-2], rt[:-1])) > 2*radius)
    need(5*(rt[-1]-radius) > 8*(eps+half)*S)
    jt = list(zip(*jac, strict=True))
    at = list(zip(*aux, strict=True))
    mu = max(norm(aux), norm(at))
    need(max(candidate_inverse_check(jac, aux), candidate_inverse_check(jt, at)) <= ETA*S)
    # 20% contraction bound over the entire parameter interval.
    lips = ETA*S+mu*(4*m*radius+ETA)
    need(5*lips < S*S)
    disp = 2*ETA*mu+max(abs(row[-1]) for row in aux)*half*16*S/5
    need(disp*S+lips*radius < S*S*radius)
    p = [-a for a in aux[-1]]
    # J^T p = -e_last. Use sum |p| to bound each entry of the perturbed RHS.
    err = 1+5*norm(at)*(ETA*S+(4*radius+ETA)*sum(map(abs, p)))//(4*S*S)
    slack = p[-1]-sum(map(abs, p[:-1]))-(m+1)*err
    need(slack > 0)
    return rt, p, err, slack


def point(m, eps):
    rt, p, err, _ = check(m, eps)
    # Integer samples Y are measured without additional perturbation.
    row = []
    for i in range(m+1):
        x = i*S
        B = 2*basis(x, S)[2]-S
        for j, t in enumerate(rt[:-1]):
            B += 2*(-1)**j*(basis(t-x, S)[2]-basis(t+x, S)[2])
        row.append((S+B)//2)
    dy = min(u-v for u, v in zip(row[1:], row))
    need(dy > S//50+100*ROOT_RAD)
    return {"epsilon": str(eps), "step_Z": enclosure(5*rt[-1]//4, 2*ROOT_RAD),
            "slope_in_epsilon": enclosure(4*p[-1], 4*err, 11),
            "step_Y": enclosure(dy, 100*ROOT_RAD, 12),
            "radii_and_T_x1e30": rt, "radius": "1e-17"}


def cover(m):
    n, r = (16, 24*S//10**5) if m == 4 else (32, 22*S//10**5)
    half = Q(1, 2048*n)
    slacks = [check(m, (2*j+1)*half, half, r)[-1] for j in range(n)]
    return {"epsilon_interval": ["0", "1/1024"], "parts": n,
            "box_radius": str(Q(r, S)), "split_slack_lower": endpoint(min(slacks), False, 6)}


if __name__ == "__main__":
    out = {m: {"points": [point(m, h) for h in [Q(0), Q(1, 2**28), Q(1, 2**10)]],
               "cover": cover(m)} for m in (4, 8)}
    print(json.dumps(out, indent=2))
