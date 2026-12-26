"""R087 synthetic checks. No project imports. Fractions for polynomials, mpmath for probes."""
from fractions import Fraction as F
from hashlib import sha256
from math import comb, lcm
from pathlib import Path
import json
import sys
from mpmath import mp

mp.dps = 85
pi = mp.pi


def need(test, label):
    if not test:
        raise ValueError(label)


def num(x):
    return mp.mpf(x.numerator)/x.denominator if isinstance(x, F) else mp.mpf(x)


def fmt(x):
    return mp.nstr(num(x), 18)


def times(p, q, k):
    return [sum(p[t]*q[i-t] for t in range(i+1)) for i in range(k+1)]


def series(h, n, k):
    """Algebraic square root followed by truncated exponentiation by squaring."""
    # sqrt((2 h^2-z)(2-z))
    prod = [4*h*h, -2*(1+h*h), F(1)]+[F(0)]*k
    root = [2*h]
    for j in range(1, k+1):
        root.append((prod[j]-sum(root[i]*root[j-i] for i in range(1, j)))/(4*h))
    power = [F(1)]+[(-root[j]-int(j == 1))/(1-h)**2 for j in range(1, k+1)]
    res = [F(1)]+[F(0)]*k
    while n:
        if n & 1:
            res = times(res, power, k)
        power = times(power, power, k)
        n >>= 1
    return res


def bank(h, maximum):
    """D^n*2*T_n((cos(y)+h^2)/(1-h^2)), in Laurent order -n,...,n."""
    u, v = h.numerator, h.denominator
    d = v*v-u*u
    polys = [[2], [v*v, 2*u*u, v*v]]
    for j in range(2, maximum+1):
        a = [0, 0]+polys[-1]+[0, 0]
        b = [0, 0]+polys[-2]+[0, 0]
        polys.append([v*v*(a[i]+a[i+2])+2*u*u*a[i+1]-d*d*b[i] for i in range(2*j+1)])
    for n, row in enumerate(polys):
        need(min(row) >= 0 and row == row[::-1], "cosine positivity")
        ext = row[n:]+[0, 0]
        odd = [ext[i]-ext[i+2] for i in range(n+1)]
        need(sum(map(abs, odd)) <= ext[0]+ext[1]+2*d**n, "sine mass")
    return polys


def filtering(h, r, k, bank_h):
    n = r-k
    q = (1-h)/(1+h)
    parts = series(h, n, k)
    need(min(parts) > 0 and (k == 0 or parts[1] == n/(2*h)), "Taylor sign")
    loss = sum(a*2**j for j, a in enumerate(parts))/q**k
    if k:
        need((F(n, k)/(h*q))**k <= loss <= (6*F(n, k)/(h*h*q))**k, "two-sided loss")
    # (1-cos y)^j has Laurent coefficients (-1)^s * C(2j,j+s)/2^j.
    p = [(-1 if s % 2 else 1)*sum(parts[j]*comb(2*j, j+s)/2**j
                                  for j in range(abs(s), k+1)) for s in range(-k, k+1)]
    common = lcm(*(z.denominator for z in p))
    integers = [int(z*common) for z in p]
    coeff = [0]*(2*r+1)
    for pos, t in enumerate(integers):
        for j, val in enumerate(bank_h[n]):
            coeff[pos+j] += t*val
    den = 2*common*(h.numerator+h.denominator)**(2*n)
    need(coeff == coeff[::-1] and sum(coeff)*2 == den*(1+q**(2*n)), "at pi")
    need(sum(t*(-1)**abs(i-r) for i, t in enumerate(coeff)) == den*(-1)**n*q**r*loss,
         "at zero")
    mu = F(coeff[r], den)
    U = loss*q**r
    need(mu > 0, "finite probe has nonpositive mean")
    need(F(max(map(abs, coeff)), den) <= mu+2*U, "absolute normalized coefficient")
    weight = sum(F(2*abs(t), j*coeff[r]) for j, t in enumerate(coeff[r+1:], 1))
    out = dict(h=str(h), R=r, K=k, mu=fmt(mu), cost=fmt(weight), log_loss=fmt(mp.log(num(loss))),
               max_coefficient=fmt(F(max(map(abs, coeff)), coeff[r])),
               vector_sha256=sha256(str([den, coeff]).encode("ascii")).hexdigest())
    if k == 0:
        out["scaled_weight_error"] = fmt(r*(num(weight)-mp.log(r)-mp.euler+mp.log(num(h))))
    return out


def tail_test():
    """Direct quadrature of the triangular window. Coefficient identity checked separately."""
    minimum = mp.inf
    discrepancy = mp.mpf(0)
    size = 0
    for X in (mp.mpf("0.001"), mp.mpf("0.5"), pi, 7*pi, 32*pi):
        for Y in (0, X/64, X/2, pi/2):
            if 2*Y > X:
                continue
            direct = (2/pi)*mp.quad(lambda t: (1-t/X)*mp.sinc(t),
                                     mp.linspace(Y, X, 1+int(mp.ceil((X-Y)/pi))),
                                     method="gauss-legendre")
            second = (2/pi)*(mp.si(X)-mp.si(Y)-(mp.cos(Y)-mp.cos(X))/X)
            discrepancy = max(discrepancy, abs(direct-second))
            minimum = min(minimum, (1-abs(direct))/(1/(1+X)+min(1, Y)))
            size += 1
    need(discrepancy < mp.mpf("1e-65") and minimum > 1/(8*pi), "triangular integral")
    err = mp.mpf(0)
    for n in range(-8, 9):
        for m in range(-8, 9):
            for u in (mp.mpf(1)/71, mp.mpf(1)/8):
                k = n+(-1)**abs(n+m)*m
                lhs = mp.sin(n*(pi-u))*mp.cos(m*u)+mp.cos(n*u)*mp.sin(m*(pi-u))
                rhs = (-1)**abs(n+1)*mp.sin(k*u)
                err = max(err, abs(lhs-rhs))
    need(err < mp.mpf("1e-65"), "diagonal identity")
    return dict(integrals=size, min_ratio=fmt(minimum), integral_error=fmt(discrepancy),
                diagonal_tests=578, diagonal_error=fmt(err))


def baseline(h, r, rho, angular=False):
    """Unnormalized R086 witness only. The second integral uses a positive beta weight."""
    h, rho = num(h), num(rho)
    q = (1-h)/(1+h)
    b = mp.sqrt(1-h*h)
    goal = pi*b/(1+h)
    pref = mp.sqrt(pi)*b*h/2

    def cut(t):
        return ((1+rho)/2*(1-t*t)/(1-rho*t*t))**6

    def envelope(t):
        return pref*(1-t)**mp.mpf("1.5")/mp.sqrt(1+t)*cut(t)

    def positive(y):
        u = 1-y*y
        return 2*u**r*envelope(-q*u)/((1+q*u)*mp.sqrt(1-q*q*u))

    mass = mp.sqrt(r)*mp.gamma(r+1)/mp.gamma(r+mp.mpf("1.5"))
    val = (4*q*mp.sqrt(r)/(b*b))*mp.quad(positive, [0, 1/mp.sqrt(r), 1])
    err = abs(val/goal/mass-cut(q))
    lip = (q+mp.mpf("12.5")*q*q)/(1-q*q)
    need(err <= lip/(2*r+3), "beta bound")
    out = dict(h=fmt(h), R=r, rho=fmt(rho), target=fmt(goal), derivative_scaled=fmt(val),
               ratio=fmt(val/goal), limit_ratio=fmt(cut(q)), beta_bound_fraction=fmt(err*(2*r+3)/lip))
    if angular:
        def carrier(theta):
            return mp.re(mp.exp(mp.j*r*theta)*envelope(mp.exp(mp.j*theta)))*2*mp.sqrt(r)/pi

        def integral(j):
            def test(theta):
                omega = 2*mp.asin(b*mp.sin(theta/2))
                return carrier(theta)/mp.sinc(omega)*(1 if j == 0 else j*mp.sinc(j*omega))
            return mp.quad(test, [0, pi/2, pi])

        direct = (-1)**r*integral(0)/q**r
        rel = abs(direct/val-1)
        null = abs(integral(r))
        leak = abs(integral(r+1)/(2*b**(2*r)*mp.sqrt(r)*envelope(0))-1)
        need(max(rel, null, leak) < mp.mpf("1e-42"), "direct angular mismatch")
        out.update(angular_relative=fmt(rel), zero_sample=fmt(null), first_sample_relative=fmt(leak))
    return out


def checks():
    filters, probes = [], []
    for h in (F(1, 16), F(1, 5), F(1, 2), F(4, 5), F(15, 16)):
        polys = bank(h, 256)
        for r in (1, 4, 16, 64, 256):
            for k in sorted({0, min(1, r//4), r//4}):
                filters.append(filtering(h, r, k, polys))
        for r in (16, 256, 4096):
            probes.append(baseline(h, r, F(3, 4), angular=(r == 16)))
            probes.append(baseline(h, r, F(999, 1000)))
    return dict(precision=mp.dps, filters=filters, tail=tail_test(), raw_witness=probes)


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--write"]), "usage: check87.py [--write]")
    result = checks()
    data = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")
    target = Path(__file__).with_name("evidence.json")
    if sys.argv[1:] == ["--write"] and not target.exists():
        with target.open("xb") as f:
            f.write(data)
    need(target.read_bytes() == data, "review numerical evidence changed")
    print(sha256(data).hexdigest(), "filters", len(result["filters"]), "witnesses", len(result["raw_witness"]))
