"""Deterministic R071 diagnostics, not an interval or a proof of uniform costs."""
import json
from mpmath import mp as m

RADII = (8, 24, 64)
BANDS = ((1,2), (3,4), (7,8))


def require(ok, *detail):
    if not ok:
        raise ArithmeticError(detail)


def beta(B):
    return m.tan(B/4)**2


def quadrature(n):
    # [0,1] Gauss rule with current precision.
    x,w = m.gauss_quadrature(n, "legendre")
    return [((a+1)/2, b/2) for a,b in zip(x,w,strict=True)]


def integrator(B,rule):
    b, q = m.sin(B/2)**2, beta(B)
    for u,weight in rule:
        z = q*(1-u*u)
        yield z, 4*q*weight/(b*(1+z)*m.sqrt(1-q*z))


def approximation(B, R, rule, corrected=True):
    """Sine coefficients for x using Chebyshev of x/sin(x) on [0,B]."""
    b = m.sin(B/2)**2
    a = 1-b
    N = R-1
    coeff = [m.zero]*R
    for z,w in integrator(B,rule):
        p = w
        coeff[0] += p
        for n in range(1,R):
            p *= -z
            coeff[n] += 2*p
        if corrected:
            coeff[N-1] += -2*p*z/(1-z*z)
            coeff[N] += 2*p*z*z/(1-z*z)
    prev, curr = [m.zero]*(R+2), [m.zero]*(R+2)
    curr[1] = m.one
    out = [m.zero]*(R+2)
    for n,cn in enumerate(coeff):
        tmp = [m.zero]*(R+2)
        for k in range(1,n+3):
            out[k] += cn*curr[k]
            if k <= N+1:
                p = (curr[k-1]+curr[k+1]-2*a*curr[k])/b
                tmp[k] = p/2 if n == 0 else p-prev[k]
        prev, curr = curr, tmp
    return out[1:-1]


def signal(coef,x):
    return m.fsum(c*m.sin((i+1)*x) for i,c in enumerate(coef))


def cost(C):
    return m.fsum(map(abs,C))


def products(C,S):
    return m.fsum(abs(ci*sj+si*cj-si*sj)
                  for ci,si in zip(C,S,strict=True) for cj,sj in zip(C,S,strict=True))


def angular(B,R):
    """Check simultaneous moment cancellation on a finite midpoint quadrature."""
    L, N = 6*R+128, R+2
    a, h = m.sqrt(m.mpf(".5")), m.mpf(".39")*m.sqrt(m.mpf(".5"))
    freq, odd, even, derivative, mass = [], [], [], m.zero, m.zero
    moments = [m.zero]*(R+1)
    for j in range(L):
        th = (2*j+1)*m.pi/(2*L)
        w = 2*m.asin(m.sin(B/2)*m.sin(th/2))
        value = m.pi*m.sqrt(N)/L * (1-m.cos(th))**2*m.cos(N*th)/m.sin(w)
        corr = -m.tan(h*w/2)*value
        otf = m.exp(-9*w*w/32)*m.sinc(w/2)
        derivative += value*w
        mass += (abs(corr)+abs(value))/otf
        freq.append(w)
        odd.append(value)
        even.append(corr)
        f0,f1,co = m.zero,m.sin(w),2*m.cos(w)
        for k in range(1,R+1):
            moments[k] += value*f1
            f0,f1 = f1,co*f1-f0

    def world(x,sgn):
        return m.fsum(e*m.cos(x*w)+sgn*o*m.sin(x*w)
                      for w,e,o in zip(freq,even,odd,strict=True))

    worst = max(map(abs,moments))
    for n in [-R,-1,0,1,R]:
        gap = world(n+h,1)-world(n-h,-1)
        worst = max(worst,abs(gap))
    require(worst < m.mpf("1e-62"),"moment",B,R,worst)
    # Sufficient for this discrete field only. The proof uses the continuous integral.
    return abs(derivative)/beta(B)**R, a/(2*max(m.one,mass))


def run(B,R,rule):
    q, N = beta(B), R+2
    factor = m.sqrt(N)*m.pi/4
    normed = factor*m.fsum(w*(1+z)**4*(z/q)**R for z,w in integrator(B,rule))
    direct, gain = angular(B,R)
    require(abs(direct-normed)<m.mpf("1e-18"),"integral",B,R,direct,normed)
    delta = min(m.mpf(".24"),m.mpf(".99")*(4*m.atan(q**m.mpf(".375"))-B))
    require(beta(B+delta)**2<q)
    C = approximation(B,R,rule)
    S = [c*m.sinc(k*delta) for k,c in enumerate(approximation(B+delta,R,rule),1)]
    x,y = 3*B/5,4*B/5
    cx,cy,sx,sy = signal(C,x),signal(C,y),signal(S,x),signal(S,y)
    joint = products(C,S)
    residual = abs(x*y-(cx*sy+sx*cy-sx*sy))/q**R
    require(joint<=2*cost(C)*cost(S)+cost(S)**2)
    plain = approximation(B,R,rule,False)
    probe = m.pi-min((m.pi-B)/2,m.mpf(".52"))*R**(-m.mpf(1)/3)
    return {"critical_cost":cost(C),"smooth_cost":cost(S),"product_cost":cost(C)**2,
            "combined_cost":joint,"max_k_times_critical_coef":max(k*abs(c) for k,c in enumerate(C,1)),
            "xy_abs_error_div_qR":residual,"probe":probe,"plain_at_probe":signal(plain,probe),
            "odd_derivative_div_qR":normed,"finite_projection_scale":gain}


def survey(dps,n):
    with m.workdps(dps):
        rule = quadrature(n)
        return {f"{u}/{v}":{str(R):run(m.pi*u/v,R,rule) for R in RADII} for u,v in BANDS}


if __name__ == "__main__":
    lo, hi = survey(84,104), survey(106,144)
    with m.workdps(108):
        for label,group in hi.items():
            for radius,row in group.items():
                for key,v in row.items():
                    err = abs(lo[label][radius][key]-v)
                    require(err < m.mpf("1e-15")*max(m.one,abs(v)),label,radius,key,err)
                    row[key] = m.nstr(v,13)
    print(json.dumps(hi,indent=2))
