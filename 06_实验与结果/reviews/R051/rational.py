"""Independent rational enclosures. Positive series and a geometric remainder only."""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt

V = F(9, 16)
D = 1 << 96


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def down(x):
    return F((D*x)//1, D)


def up(x):
    return -down(-x)


def arctan(q):
    # S_24 is the sum of the first 24 terms, ending with a negative term.
    s = sum(F((-1)**i, (2*i+1)*q**(2*i+1)) for i in range(24))
    return s, s+F(1, 49*q**49)


@lru_cache(None)
def normalizer(var):
    a, b = arctan(5)
    c, d = arctan(239)
    lo, hi = 16*a-4*d, 16*b-4*c
    check(F(3141592653589793, 10**15) < lo < hi < F(3141592653589794, 10**15), "pi")
    lower = isqrt((F(D**2, 2)/(hi*var))//1)
    upper = isqrt((F(D**2, 2)/(lo*var))//1)+1
    return F(lower, D), F(upper, D)


def product(a, iv):
    return (a*iv[0], a*iv[1]) if a >= 0 else (a*iv[1], a*iv[0])


def subtract(u, v):
    return u[0]-v[1], u[1]-v[0]


def plus(u, v):
    return u[0]+v[0], u[1]+v[1]


@lru_cache(maxsize=400)
def normal(x, var=V):
    """Enclose CDF, PDF, PDF' using exp(+v) and integral exp(v*(1-t*t))."""
    if x < 0:
        c, p, d = normal(-x, var)
        return (1-c[1], 1-c[0]), p, (-d[1], -d[0])
    v = F(x*x, 2*var)
    check(0 <= v <= 90, "audit series domain")
    a = b = e = h = F(1)
    n = 224
    for i in range(1, n+1):
        a *= v/i
        b *= 2*v/(2*i+1)
        e += a
        h += b
    eu = e+a*v/(n+1)/(1-v/(n+2))
    hu = h+b*2*v/(2*n+3)/(1-2*v/(2*n+5))
    l, u = normalizer(var)
    p, q = l/eu, u/e
    cdf = (down(F(1, 2)+x*h*p), up(F(1, 2)+x*hu*q))
    density = down(p), up(q)
    return cdf, density, product(-x/var, density)


def box_step(x, var):
    def primitive(t):
        cdf, pdf, _ = normal(t, var)
        return plus(product(t, cdf), product(var, pdf))
    return subtract(primitive(x+F(1, 2)), primitive(x-F(1, 2)))


def tv_case(pm, n, d, eps, tau, sparse_noise=False):
    """Step smoothed by Gaussian tau. Enclose all exact physical readings."""
    i = n//2-1
    v = V+tau*tau
    frames, errors = [], []
    for shift in (F(0), d):
        y = []
        for j in range(n):
            x = j-i-(1+d)/2+shift
            lo, hi = box_step(x, v)
            sign = 1 if j > i else -1
            if sparse_noise and j not in (i, i+1):
                sign = 0
            raw = (lo+hi)/2+sign*F(99, 100)*eps
            value = F(round(raw*2**48), 2**48)
            errors.append(max(abs(value-lo), abs(value-hi)))
            y.append(value)
        frames.append(y)
    y, z = frames
    if sparse_noise:
        check(0 <= min(y+z) <= max(y+z) <= 1, "physical reading range")
    same = max(abs(a-b) for a, b in zip(y, z))
    tv_hi = 2*box_step(F(1, 2), V)[1]-1
    floor = F(16, 9)*(z[i+1]-y[i]-2*eps-tv_hi)
    out = pm.interval(y, z, eps)
    check(max(errors) <= eps and same < 2*eps and 0 < floor <= d, "TV witness")
    check(out[0] <= 0 < d <= out[1], "missed abstention")
    return dict(n=n, d=str(d), tau=str(tau), eps=str(eps), sparse_noise=sparse_noise,
                max_actual_noise_upper=float(max(errors)),
                y_i=str(y[i]), z_i_plus_1=str(z[i+1]), max_same=float(same),
                tv1_upper_rounded=float(tv_hi), strict_positive_d_floor_1e12=(floor*10**12)//1,
                outer=list(out))


def table_check(k):
    q, p, s, e = k.Q, k.P, k.S, k.E
    check((q, p, s, e) == (32, 1 << 20, 1 << 29, 1 << 32), "scales")
    table = k._table()
    worst, width = [(F(0), -1)]*3, F(0)
    for j in range(9*q+1):
        x = F(j, q)
        for order, (left, right) in enumerate(zip(normal(x-F(1, 2)), normal(x+F(1, 2)), strict=True)):
            lo, hi = subtract(right, left)
            width = max(width, hi-lo)
            value = int(table[order, j])
            err = max(abs(s*lo-value), abs(s*hi-value))
            check(err < 2, "kernel underbudget")
            worst[order] = max(worst[order], (err, j))
    check(all(int(t) == 0 for t in table[:, -1]), "clip support")
    # K, K', K'' at |x|>=9: G and |G'| decrease beyond 8.5.
    _, pdf, grad = normal(F(17, 2))
    far = 2*max(pdf[1], -grad[0])
    check(s*far < 2, "clipped kernel")
    tails = 2*V*normal(F(7))[1][1]/7
    reserve = F(4096, e)
    cost = 16*(F(12, 384*q**4)+F(4, s))+tails
    check(cost < reserve and tails < F(1, 10**15), "continuous margin")
    maxmass = 1025*10*p*s+15
    endpoint = (maxmass//16)+5*p*(4096+2*e)
    check(max(maxmass, endpoint, 10*p*s+3*q) < 2**63, "int64")
    return dict(entries=table.size, max_abs_in_table_units=[float(z[0]) for z in worst],
                argmax_index=[z[1] for z in worst], max_bracket_width=float(width),
                beyond_9_upper=float(far), tail_per_unit=float(tails), reserve_per_unit=float(reserve),
                required_per_unit=float(cost), int64_mass_upper=maxmass, endpoint_upper=endpoint)
