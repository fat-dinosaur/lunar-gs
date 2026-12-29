"""Finite certificates for LOWER.md. All decisions use integers or fractions."""
from fractions import Fraction as F
from math import isqrt
import json


def check(ok):
    if not ok:
        raise ArithmeticError("certificate failed")


def bracket(q, digits=10):
    d = 10**digits

    def show(n):
        return f"{n//d}.{n%d:0{digits}d}"

    check(q >= 0)
    return [show(int(q*d)), show(-((-q*d)//1))]


def mean(x):
    return (x[0]+x[2])/2


def example(e, u, n, th_lo, th_hi):
    check(1 <= th_lo <= th_hi < 2 and n >= 2)
    h = tuple(e*(1+i*u) for i in range(3))
    low = tuple(q/(1+2*q) for q in h)
    d = tuple(q-p for q,p in zip(h,low))
    worlds = (h, tuple(h[i]-(1-F(i,2))*d[0] for i in range(3)),
              tuple(h[i]-F(i,2)*d[2] for i in range(3)))
    for row in worlds:
        check(row[1] == mean(row))
        check(all(low[i] <= row[i] <= h[i] for i in range(3)))
    old = (low[0], mean(low), low[2])
    step = mean(d)
    check(step+old[1] == h[1])
    check(1/min(w[0] for w in worlds)-1/h[0] == 2)  # independent radius 1
    top = max(h[2],old[2]+n*step)

    def plane(t):
        cap = tuple(q/(1+(2-t)*q) for q in h)
        return (cap[0],mean(cap),cap[2]), h[1]/(1+t*h[1])-mean(cap)

    # Lower bound at th_hi applies to any smaller budget.
    cap, slope = plane(th_hi)
    check(slope > 0 and 1-F(n,2) <= 0)
    necessary = 1/low[0]-1/(cap[0]+n*slope)
    # Feasible upper bound at th_lo applies to any larger budget.
    base, g = plane(th_lo)
    check(0 < g < step and base[1] == mean(base))
    worst = F(0)
    for i in range(3):
        check(low[0] <= base[i] <= base[i]+n*g <= top)
        check(base[i]+g <= old[i]+step)
        # j=0 explicit. At all j>=1 the action depth is no smaller than
        # old, and never exceeds the nearest truth plus th_lo.
        check(1/(base[i]+g) <= 1/h[i]+th_lo)
        for w in worlds:
            check((1/base[i]-1/w[i])**2 <= (1/old[i]-1/w[i])**2+th_lo**2)
            # Monotone depths and constant worlds => endpoints suffice.
            for j in (0,n):
                worst = max(worst, abs(1/(base[i]+j*g)-1/w[i]))
    check(1 < necessary <= worst)
    return dict(e=str(e), u=str(u), rows=n+1, kappa=bracket(top/low[0]),
                D2_equals_2D1=d[2]==2*d[1], R_lower=bracket(necessary)[0],
                R_upper=bracket(worst)[1], scaled_lower=bracket(necessary*e)[0],
                G_over_e_cubed_lower=bracket(slope/e**3)[0])


def run():
    # Rational enclosure, J = 1+(7-4*sqrt(2))/17.
    d = 10**30
    a = isqrt(2*d*d)
    lo = 1+(7-4*F(a+1,d))/17
    hi = 1+(7-4*F(a,d))/17
    results = {"J": [bracket(lo,16)[0],bracket(hi,16)[1]],"critical":[]}
    for k in (100, 1000, 10000):
        u = F(isqrt(k*k//2)+1,k)
        e = (2*u*u-1)/(2*(1+u)*(1+2*u))
        n = 1//(e*e)
        row = example(e, u, n, lo, hi)
        check(row["D2_equals_2D1"])
        results["critical"].append(row)
    results["theta_21_over_20"] = [
        example(F(1,n), F(1,2), n, F(21,20), F(21,20))
        for n in (1000, 10000, 100000)
    ]
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
