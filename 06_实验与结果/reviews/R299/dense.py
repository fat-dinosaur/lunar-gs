"""R299 连续临界处两轴加密，按 DENSE_PLAN 给出的三个短边复核。"""
from fractions import Fraction as F
import json
from math import gcd

K = F("2.4")
theta = F("1.071796769724491")
assert 0 < 8-theta and (8-theta)**2 < 48  # θ > 8 - 4√3


def low(v):
    q = v*10**12 // 1
    i, f = divmod(abs(q), 10**12)
    return f"{'-' if q < 0 else ''}{i}.{f:012d}"


def verify(k, m):
    n = m**4
    e = F(1, 10**8*m*m*n)
    u = F("1.3660254")-F("0.2")/m
    t = F(k, m)
    assert gcd(k, m) == 1 and 0 < t < 1
    j = -pow(k, -1, m) % m
    ell = (1+k*j)//m
    assert 0 < ell < n and m*ell-k*j == 1
    c, contact = min(((1+u*F(i, m))**2*m/i, i) for i in range(1, m+1))
    A = 2*e**2/(1+2*e)
    B = 2*e**2*c/(1+2*e*(1+u))
    h = (1-t)*A+t*B
    vals = []
    for i in range(m+1):
        x = F(i, m)
        H = e*(1+u*x)
        truth = (H, H-A*(1-x), H-B*x)
        assert min(truth) > 0 and 1/min(truth)-1/max(truth) <= 2
        if i == 0:
            assert 1/min(truth)-1/max(truth) == 2
        vals.extend(truth)
        for y in (0, n):
            vals.append(H-A*(1-x)-B*x+(m*y-i*j)*h)
        if i in (0, m, k):
            y, anchor = {0: (0, truth[1]), m: (j, truth[2]), k: (ell, H)}[i]
            assert H-A*(1-x)-B*x+(m*y-i*j)*h == anchor
    assert min(vals) > 0 and max(vals) <= K*min(vals)
    D = 1-t+t*(1+u)**2+(1+t*u)**2
    G = 2*(1-t+t*c)-theta*D
    H = e*(1+t*u)
    P = 1/(1/H+theta)
    assert theta*(1+u)*e < 1
    g = P-(1-t)/(1/(e-A)-theta)-t/(1/(e*(1+u)-B)-theta)
    last = P+(n-ell)*m*g
    gap = max(F(1), 1/H-1/last) if g > 0 else F(1)
    return dict(k=k, m=m, n=n, j=j, ell=ell, contact=contact, contact_expected=m-k,
                m2_G_floor=low(m*m*G), m2_g_e2_floor=low(m*m*g/e**2),
                R_floor=low(gap), R_m_n_floor=low(gap*m/n), separated=gap > 1)


if __name__ == "__main__":
    print(json.dumps([verify(k, m) for k, m in [(11, 41), (41, 153), (153, 571)]],
                     sort_keys=True, indent=2))
