"""Tiny exact oracle for testing a future streaming evaluator. Scalar inputs in one unit."""
from fractions import Fraction as F


def _f(x):
    return x if isinstance(x,F) else F(str(x))


def audit_one(old_pool,old,new_pool,new,tol,interval=None):
    """old/new are selected values, None for refusal. Labels lie in a closed interval or R.
    Return per-outcome ranges with one shared label. Different outcomes need not attain
    their extrema simultaneously. The candidate lists must contain all delivered outputs.
    """
    a = tuple(map(_f,old_pool))
    b = tuple(map(_f,new_pool))
    p = () if old is None else (_f(old),)
    q = () if new is None else (_f(new),)
    h = _f(tol)
    if h<0 or not set(p)<=set(a) or not set(q)<=set(b):
        raise ValueError("threshold or output")
    knots = {y+t for y in a+b for t in (-h,h)}
    if interval is None:
        lo,hi = min(knots,default=0)-1,max(knots,default=0)+1
    else:
        lo,hi = map(_f,interval)
        if hi<lo:
            raise ValueError("empty interval")
    z = sorted({lo,hi}|{t for t in knots if lo<=t<=hi})
    probes = z+[(u+v)/F(2) for u,v in zip(z,z[1:])]
    states = []
    for x in probes:
        hit = lambda pool:int(any(abs(t-x)<=h for t in pool))
        u,v,j,k = map(hit,(a,b,p,q))
        states.append(dict(pool=v-u,old_regret=u-j,new_regret=v-k,choice_gain=(u-j)-(v-k),
                           delivered=k-j,rescue=k*(1-j),damage=j*(1-k)))
    return {key:(min(r[key] for r in states),max(r[key] for r in states)) for key in states[0]}
