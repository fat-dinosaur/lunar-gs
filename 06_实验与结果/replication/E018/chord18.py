"""A short independent baseline: piecewise linear interpolation with a curvature budget.

For x in [0,1], noise on the two interpolated observations and the target
is covered by 2 eps. The smooth part has |A''| <= 2*phi(1)/sigma**2 < 7/8.
Thus |target - a - x*(b-a)| <= 2*eps + (7/16)*x*(1-x).
Each of the two signed inequalities is convex quadratic in x=|d|.
Inputs restricted to the study's binary64 measurements and binary budgets.
"""
from math import isqrt, lcm, isfinite

Q=1<<40


def side(y,z,eps,sign):
    ratios=[float(k).as_integer_ratio() for k in (*y,*z,eps)]
    scale=lcm(16,*(b for a,b in ratios))
    u=[a*(scale//b) for a,b in ratios]
    n=len(y)
    first,second=u[:n],u[n:2*n]
    e=u[-1]
    lo,hi=0,Q//2
    a=7*scale//16
    for frame,target,step in [(first,second,sign),(second,first,-sign)]:
        for i in range(n):
            if not 0<=i+step<n:
                continue
            slope=frame[i+step]-frame[i]
            delta=target[i]-frame[i]
            for s in (-1,1):
                b=-a-s*slope
                c=s*delta-2*e
                det=b*b-4*a*c
                if det<0:
                    return None
                # ceil(Q sqrt(det)) using only Python integers.
                root=isqrt(det*Q*Q)
                root+=int(root*root<det*Q*Q)
                lo=max(lo,(-b*Q-root)//(2*a))
                hi=min(hi,-((b*Q-root)//(2*a)))
                if lo>hi:
                    return None
    return (lo,hi) if sign==1 else (-hi,-lo)


def interval(y,z,eps):
    if (len(y)!=len(z) or len(y) not in (9,17) or eps not in (2.**-28,2.**-10)
            or not all(isfinite(float(v)) for v in (*y,*z))):
        raise ValueError("study vectors only")
    halves=[k for s in (-1,1) if (k:=side(y,z,eps,s)) is not None]
    if not halves:
        raise ValueError("empty chord hull")
    return min(p[0] for p in halves)/Q,max(p[1] for p in halves)/Q
