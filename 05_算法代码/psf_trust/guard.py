"""A posteriori moment and transport certificate. No camera or material model."""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import factorial, isfinite, isqrt, nextafter

import numpy as np


S = 1 << 64
INPUT_ERROR = Q(1, 2**35)
# Includes independent rounding of point and center to our integer coordinate grid.
DELTA = INPUT_ERROR + Q(2, S)
EXP = [(i, n-i) for n in range(6) for i in range(n+1)]


@dataclass(frozen=True)
class Envelope:
    value: Q
    slope: Q
    radius0: Q
    radius1: Q
    curvature: Q
    spacing: Q


@dataclass(frozen=True)
class Guard:
    status: str
    branches: tuple  # (sign, lower magnitude, upper magnitude) in exact rational arithmetic

    def protect(self, proposal):
        """Return a binary64 signed step at or inside the conservative bound."""
        if self.status != "move" or not isfinite(proposal):
            return 0.0
        sign, lo, _ = self.branches[0]
        if sign*proposal <= 0:
            return 0.0
        limit = float(lo)
        if Q(limit) > lo:
            limit = nextafter(limit,0.)
        return sign*min(abs(proposal),limit)

    def contains(self,t):
        t = Q(t)
        return any(lo <= sign*t <= hi for sign,lo,hi in self.branches)


def _integer(x):
    return round(float(x)*S)


def _moments(h):
    # Full Gaussian moments give upper bounds for all even powers after
    # convolution with an independent centered uniform variable.
    s,b = 3*h/4, 9*h/20
    m2 = s*s+b*b/3
    m4 = 3*s**4+2*s*s*b*b+b**4/5
    m6 = 15*s**6+15*s**4*b*b+3*s*s*b**4+b**6/7
    r4 = 2*m4+2*m2**2
    r6 = 2*m6+6*m4*m2
    r5 = Q(isqrt(int(r4*r6*S*S))+1,S)
    return (Q(1),Q(0),m2,Q(0),m4,Q(0)),r5,r6


def certify(points, velocity, material, weights, tangent, center, spacing, bounds):
    """Active samples only. weights and tangent may come from any numerical solver."""
    h = Q(float(spacing))
    if not 0 < h <= Q(1,2):
        raise ValueError("outside the spacing contract")
    arrays = [np.asarray(a) for a in (points,velocity,material,weights,tangent,center)]
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in arrays):
        raise ValueError("expected finite binary64 inputs")
    size = len(weights)
    if size==0 or [v.shape for v in arrays] != [(size,2),(size,2),(size,),(size,),(size,),(2,)]:
        raise ValueError("invalid sample dimensions")
    if any(abs(Q(float(q)))+h*Q("6.45")+DELTA > bounds.extent for q in center):
        raise ValueError("detector outside smoothness domain")
    qx,qy = map(_integer,center)
    moment = {k:0 for k in EXP}
    rate = moment.copy()
    sum_w = sum_d = sum_wv = w5 = wv5 = w6 = d6 = value = slope = 0
    for p,v,mat,a,b in zip(*arrays[:5],strict=True):
        x,y = _integer(p[0])-qx,_integer(p[1])-qy
        if Q(max(abs(x+qx),abs(y+qy)),S)+DELTA > bounds.extent:
            raise ValueError("sample outside smoothness domain")
        vx,vy = map(_integer,v)
        w,d,c = _integer(a),_integer(b),_integer(mat)
        r = isqrt(x*x+y*y)+1
        speed = isqrt(vx*vx+vy*vy)+1
        sum_w += abs(w)
        sum_d += abs(d)
        sum_wv += abs(w)*speed
        w5 += abs(w)*r**5
        wv5 += abs(w)*speed*r**5
        w6 += abs(w)*r**6
        d6 += abs(d)*r**6
        value += w*c
        slope += d*c
        X,Y = [x**k for k in range(6)], [y**k for k in range(6)]
        for i,j in EXP:
            monomial = X[i]*Y[j]
            change = 0
            if i:
                change += i*vx*X[i-1]*Y[j]
            if j:
                change += j*vy*X[i]*Y[j-1]
            moment[i,j] += w*monomial
            rate[i,j] += d*monomial+w*change

    F,G = bounds.F,bounds.G
    if len(F)!=7 or len(G)!=6 or any(type(v) is not Q or v < 0 for v in (*F,*G,bounds.H)):
        raise ValueError('expected nonnegative rational smoothness bounds')
    mu,R5,R6 = _moments(h)
    U = DELTA*(1+F[1])*Q(sum_w,S) + F[6]*(R6+Q(w6,S**7))/720
    V = (DELTA*((1+F[1])*Q(sum_d,S) + (G[1]+F[1])*Q(sum_w,S) + F[2]*Q(sum_wv,S**2))
         + G[5]*(R5+Q(w5,S**6))/120 + F[6]*(Q(wv5,S**7)/120+Q(d6,S**7)/720))
    for i,j in EXP:
        n = i+j
        denom = S**(1+n)
        scale = factorial(i)*factorial(j)
        tail = 2*h**n/Q(10**9) if n and not (i%2 or j%2) else Q(0)
        missing = abs(Q(moment[i,j],denom)-mu[i]*mu[j])+tail
        U += F[n]*missing/scale
        V += F[n]*abs(Q(rate[i,j],denom))/scale
        if n <= 4:
            V += G[n]*missing/scale
    return Envelope(Q(value,S*S),Q(slope,S*S),U,V,bounds.H,h)


def decide(envelopes, observations, spacing, eps=INPUT_ERROR):
    """Intersect sign-conditioned linear outer bounds on |t|, using all observations."""
    if not envelopes or len(envelopes) != len(observations):
        raise ValueError("missing observations")
    eps,T = Q(eps), Q(float(spacing))/40
    if eps < 0 or T<=0 or any(e.spacing != 40*T for e in envelopes):
        raise ValueError("invalid range")
    branches = []
    for sign in (-1,1):
        lo,hi = Q(0),T
        for e,y in zip(envelopes,observations,strict=True):
            residual = Q(float(y))-e.value
            U = eps+e.radius0
            V = e.radius1+e.curvature*T/2
            for sense in (-1,1):
                # coeff * |t| >= rhs
                coeff = sense*sign*e.slope+V
                rhs = sense*residual-U
                if coeff>0:
                    lo = max(lo,rhs/coeff)
                elif coeff<0:
                    hi = min(hi,rhs/coeff)
                elif rhs>0:
                    hi = Q(-1)
        if lo<=hi:
            branches.append((sign,lo,hi))
    status = "move" if len(branches)==1 and branches[0][1]>0 else ("ambiguous" if branches else "empty")
    return Guard(status,tuple(branches))
