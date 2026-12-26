"""Prove that wrong directions cannot improve the proposed noise witnesses."""
import sys
from pathlib import Path
from fractions import Fraction as Q
from math import isqrt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"psf_optimum"))
from fixed import PI, S, basis, need


def exp_neg(a):
    v = ans = Q(1)
    for k in range(1, 128):
        v *= -a/k
        ans += v
    need(abs(v) < Q(1, 10**50))
    return ans


def cauchy(weights):
    """Weighted Gaussian L2 bound for the L1 norm after box convolution."""
    s = Q(3, 4)
    total = sum(a*b*(1+s*s/2+(Q(x+y)/2)**2)*exp_neg((x-y)**2/(4*s*s))
                for x, a in weights.items() for y, b in weights.items())
    pi_root = Q(isqrt(round(PI*10**80))+2, 10**40)
    return pi_root*(total+Q(1, 10**45))/(2*s)


def alternation():
    # Bound g_j + g_(j+1) divided by two, for g = observed y-z.
    c = {}
    for i, p in zip(range(-1, 3), [136, 3388, 1612, -136], strict=True):
        # translate by -3/4 for a smaller Cauchy bound
        c[i-Q(3, 4)] = Q(int(i in (0, 1)), 2)-Q(p, 10000)
        c[i-Q(1, 4)] = -Q(p, 10000)
    need(0 < cauchy(c) < Q(".025")**2)
    need(Q(".025")+2*sum(map(abs, c.values()))/1024 < Q(".028"))
    # Two successive edges of either frame cannot have the same sign.
    w = {Q(-1, 2): 1, Q(1, 2): 1, -2: Q(".04"), -1: Q("-.37"),
         0: Q("-1.34"), 1: Q("-.37"), 2: Q(".04")}
    need(0 < cauchy(w) < Q(".059")**2)
    need(Q(".059")+2*sum(map(abs, w.values()))/1024 < Q(".068"))


# Coefficients were chosen after exploratory first-order fitting.
# The quadrature below independently verifies them as rational upper bounds.
WEIGHTS = {
    4: ([66893, 33107], [8072, -24855, 171592, -250000, 167389,
                         314, -88510, 25169, -7758]),
    8: ([45129, 21032, 13624, 9202, 6386, 4627],
        [1226, -3737, 24701, -27531, 38970, -57066, 86641, -165403, 112913,
         180, 180, 180, 180, 180, -12955, 3918, -1046]),
}


def aligned_bound(m):
    """Upper bound u + v*eps on all-edge minimum with aligned central edges."""
    edge, p = WEIGHTS[m]
    need(sum(edge) == 100000 and min(edge) >= 0 and len(edge) <= m-2)
    grid, den = 128, 10**6
    b = {i: 0 for i in range(-m, m+1)}
    for i, numerator in enumerate(edge):
        # Mean over left/right reflected edges, each mean over the two frames.
        for j in (i, -1-i):
            b[j] += 5*numerator*(-1 if j % 2 else 1)
            b[j+1] -= 5*numerator*(-1 if j % 2 else 1)
    coeff = {}
    for j in b:
        coeff[grid*j] = b[j]-2*p[j+m]
        coeff[grid*j+grid//2] = 2*p[j+m]
    norm = Q(sum(map(abs, coeff.values())), den)
    left, right = min(coeff)-13*grid, max(coeff)+13*grid
    samples = [basis(j*S//grid, S)[0] for j in range((2*m+14)*grid+1)]
    value = 0
    for j in range(left, right+1):
        v = sum(u*samples[abs(j-t)] for t, u in coeff.items())
        value += abs(v)*(1 if j in (left, right) else 2)
    trap = Q(value, 2*grid*S*den)
    margin = norm*(Q(100*(right-left), grid*S) + Q(4, 9*grid*grid) + Q(1, 10**54))
    # b is twice the desired sensitivity.
    return (trap+margin)/2, norm


if __name__ == "__main__":
    alternation()
    for m in (4, 8):
        u, v = aligned_bound(m)
        print(m, float(u), float(v), float(u+v/1024))
