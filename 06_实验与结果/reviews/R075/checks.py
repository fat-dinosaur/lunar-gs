"""R075 diagnostics. Generated frequencies and deterministic arithmetic only."""
import json
import os
for lib in ["OPENBLAS","OMP","MKL","BLIS","NUMEXPR"]:
    os.environ[lib+"_NUM_THREADS"] = "1"
import numpy as np
from mpmath import mp as m


def require(condition, *data):
    if not condition:
        raise ArithmeticError(data)


def out(x):
    return m.nstr(x,12)


def sector(R, wide):
    # Interpolate one off-band frequency at the roots of a Chebyshev polynomial.
    B, u = (3*m.pi/4 if wide else m.pi/2), m.mpf(".5")
    L = m.sin(m.sqrt(B**2-u**2)/2)**2
    q = m.tan(B/4)**2
    target = m.pi-u
    arg = (m.cos(target)-1+L)/L
    require(arg < -1)
    TR = (-1)**R*m.cosh(R*m.acosh(-arg))
    moments = [m.zero]*(R+1)
    norm, mass, deriv = m.zero,m.zero,m.zero
    for j in range(R):
        theta = (2*j+1)*m.pi/(2*R)
        z = m.cos(theta)
        x = m.acos(1-L+L*z)
        require(x*x+u*u<B*B)
        # Unscaled signed measure. Test its moments before multiplying by q**R.
        w = m.sin(target)*TR*m.sin(theta)*(-1)**j/(R*(arg-z)*m.sin(x))
        norm += abs(w)
        K = m.exp(-9*(x*x+u*u)/32)*m.sinc(x/2)*m.sinc(u/2)
        # Each of two sine times cosine waves splits into two signed frequencies.
        # At t <= 1/2 the modulus of the common even correction is <= tan(B/4).
        mass += 2*(1+m.tan(B/4))*abs(w)/K
        deriv += x*w
        a,b,c = m.zero,m.sin(x),2*m.cos(x)
        for n in range(1,R+1):
            moments[n] += w*b
            a,b = b,c*b-a
    worst = max(abs(v-(-1)**(n+1)*m.sin(n*u)) for n,v in enumerate(moments))
    require(worst < m.mpf("1e-48"),wide,R,worst)
    # From the exact parity identity, the maximum over both signs and all
    # (n,m) is <= max_{|j|<=2R}|sin(ju)| plus the interpolation discrepancy.
    cap = max(abs(m.sin(j*u)) for j in range(2*R+1))+2*worst
    require(cap<1)
    return {"B_pi":"3/4" if wide else "1/2","u":"1/2","R":R,
            "seed_exponent_gap":out(-m.log(q)-m.acosh(-arg)),
            "scaled_TV_one_axis":out(q**R*norm),"material_deviation_bound":out(q**R*mass),
            "sample_cap":out(cap),"one_axis_derivative_div_epsilon":out(deriv),
            "unscaled_moment_error_below":"1e-48"}


def deficit(R):
    # Finite slope set as a diagnostic only. The theorem averages a continuum.
    h, u0 = 1/m.sqrt(R),m.mpf(".65")
    def angle(k):
        if k==0:
            return m.zero
        return (2/m.pi)*(m.si(k*u0)-m.si(k*h)-(m.cos(k*h)-m.cos(k*u0))/(k*u0))
    a = [abs(angle(m.mpf(k)/4)) for k in range(12*R+1)]
    low = m.inf
    for i in range(R+1):
        for j in range(R+1):
            if i+j == 0:
                continue
            for sign in (-1,1):
                cost = m.fsum(a[abs(4*i+sign*s*j)] for s in range(4,9))/5
                gap = (1-cost)/min(1,h*(i+j))
                low = min(low,gap)
    require(low > m.mpf(".01"))
    return {"R":R,"h":out(h),"min_gap_div_scale":out(low)}


def wiener(p, n):
    # Sixfold average of [-1/6,1/6]. Enough derivatives for the test j=0.
    x = np.arange(n,dtype=float)*(2*np.pi/n)
    a = np.sinc(p*(1-np.cos(x))/(6*np.pi))**6
    norm = lambda v: float(np.abs(np.fft.fft(v)).sum()/n)
    return norm(a), (1+p)**.5*norm(a*np.sin(x))


def cross(p):
    low, high = wiener(p,2**15),wiener(p,2**16)
    require(max(abs(a-b) for a,b in zip(low,high,strict=True))<1e-6)
    return {"pc":p,"coeff_l1":round(high[0],7),"weighted_scaled_l1":round(high[1],7)}


if __name__ == "__main__":
    with m.workdps(190):
        waves = [sector(r,True) for r in (64,128,192)]+[sector(64,False)]
        require(m.mpf(waves[2]["material_deviation_bound"]) < m.mpf(".5"))
        gaps = [deficit(r) for r in (16,64)]
    print(json.dumps({"waves":waves,"deficits":gaps,
                      "wiener":[cross(2**i) for i in (0,3,6,9,12,15)]},indent=2))
