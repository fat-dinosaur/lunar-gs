"""R077. Smooth Gauss rules, independent changes of variable and finite lifts."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[name] = "1"

import json
import sys
from functools import lru_cache
from pathlib import Path
from mpmath import mp

OUT = Path(__file__).with_name("results.json")
PREC = 76


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def fmt(v):
    return mp.nstr(v, 15)


@lru_cache(None)
def nodes(prec):
    with mp.workdps(prec):
        x, w = mp.gauss_quadrature(212, "legendre")
        return [(mp.pi*(1+a)/2, b/2) for a, b in zip(x, w)]


def H(x):
    return mp.exp(-9*x*x/32)*mp.sinc(x/2)


def form(B, t):
    b, h = mp.sin(B/2), mp.cos(B/2)
    q = mp.tan(B/4)**2
    return b, h, q


def tau(B, t, y):
    return 2*t*mp.atan(mp.tan(B/2)*mp.sin(y/2))


def solve(B, t, grid):
    if t*mp.tan(B/2) <= 1+mp.mpf("1e-67"):
        return mp.mpf(1)
    data = [(mp.cos(tau(B, t, y)), w) for y, w in grid]

    def score(x):
        return mp.fsum(w*(c-x)/(1+x*x-2*x*c) for c, w in data)

    a, b = 0, mp.mpf(1)
    for _ in range(155):
        x = (a+b)/2
        if score(x) > 0:
            a = x
        else:
            b = x
    check(abs(score(x)) < mp.mpf("1e-39"), "interior root")
    return x


def independent(B, t, lam):
    b, h, q = form(B, t)

    def integrand(x):
        y = x/2
        omega = 2*mp.asin(b*mp.sin(y))
        slope = b*mp.cos(y)/mp.cos(omega/2)
        bend = b*h*h*mp.sin(y)/(2*mp.cos(omega/2)**3)
        k = mp.sqrt(mp.pi*bend/(8*slope))
        r = mp.sin(t*omega)/mp.sqrt((1-lam)**2+4*lam*mp.sin(t*omega/2)**2)
        return ((1-q*q)/(1+2*q*mp.cos(x)+q*q)
                * mp.log(H(omega)*mp.sin(omega)*k*r))

    return mp.sqrt(mp.pi/h)*mp.exp(mp.quad(integrand, [0, mp.pi/2, mp.pi])/mp.pi)


def constants(B, t, label):
    grid = nodes(mp.dps)
    b, h, q = form(B, t)
    lam = solve(B, t, grid)
    total = mp.mpf(0)
    for y, weight in grid:
        z = tau(B, t, y)
        if lam == 1:
            factor = mp.cos(z/2)
        else:
            # Factor out sin(y/2), whose log average is -log 2.
            factor = mp.sin(z)/(2*mp.sin(y/2)*mp.sqrt((1-lam)**2+4*lam*mp.sin(z/2)**2))
        total += weight*mp.log(H(z/t)*factor)
    free = mp.pi*mp.sqrt(q)/2*mp.exp(total)
    direct = independent(B, t, lam)
    check(abs(direct/free-1) < mp.mpf("1e-24"), ("change of variable", direct, free))
    if lam < 1:
        def deriv(x):
            z = t*2*mp.asin(b*mp.sin(x/2))
            return ((1-q*q)/(1+2*q*mp.cos(x)+q*q)
                    * (mp.cos(z)-lam)/((1-lam)**2+4*lam*mp.sin(z/2)**2))
        err = abs(mp.quad(deriv, [0, mp.pi/2, mp.pi])/mp.pi)
        check(err < mp.mpf("1e-20"), ("root cross-check", err))
    else:
        err = 0
    C = mp.pi/mp.sin(mp.pi*t)+mp.fsum(w*y/mp.tan(t*y) for y, w in grid)
    kap = mp.euler-mp.log(h)
    return dict(case=label, B=fmt(B), t=fmt(t), q=fmt(q), lam=fmt(lam),
                kappa=fmt(kap), two_frame=fmt(C), free=fmt(free),
                additive=fmt(kap+C+free), relative_crosscheck=mp.nstr(abs(direct/free-1), 4),
                root_equation_error=mp.nstr(err, 4))


def angular(B, t):
    b, h, q = form(B, t)
    for th, wt in nodes(mp.dps):
        om = 2*mp.asin(b*mp.sin(th/2))
        yield th, om, wt*mp.pi


def data_at(B, R, pattern):
    _, _, q = form(B, 0)
    eps = q**R
    ns = range(-R, R+1)
    if pattern == "alternating":
        D = {n: 2*eps*(1 if n > 0 else -1)*(-1)**(abs(n)+1) for n in ns}
        D[0] = -2*eps
        E = {n: 2*eps*(-1)**abs(n) for n in ns}
    elif pattern == "mixed":
        D = {n: eps*((7*n+2) % 13-6)/3 for n in ns}
        E = {n: eps*((n*n-9*n+1) % 17-8)/4 for n in ns}
    else:
        raise ValueError("unknown diagnostic")
    return D, E


def moments(data, R, L):
    # Ordinary Laurent recursion for T_j((cos x - 1 + L)/L).
    prior, current = {}, {0:mp.mpf(1)}
    coeff = []
    for k in range(R+1):
        cosine = mp.fsum(c*(data[i]+data[-i])/2 for i, c in current.items())
        sine = (mp.fsum(c*(data[i+1]-data[-i-1])/2 for i, c in current.items())
                if k < R else mp.mpf(0))
        coeff.append((cosine, sine))
        ratio = (1 if k else mp.mpf("0.5"))/L
        nxt = {i: ratio*(current.get(i-1, 0)+current.get(i+1, 0)-2*(1-L)*current.get(i, 0))
                -prior.get(i, 0) for i in range(-k-1, k+2)}
        prior, current = current, nxt
    return coeff


def lift(B, t, R, pattern):
    b, h, q = form(B, t)
    d, e = data_at(B, R, pattern)
    pairs = (moments(d, R, b*b), moments(e, R, b*b))
    coeff = []
    for th, om, weight in angular(B, t):
        cs = [mp.cos(k*th) for k in range(R+4)]
        vals = []
        for table in pairs:
            z = 0
            for k, (a, u) in enumerate(table):
                p = R+1-k
                v = (cs[k]-(p+1)*(p+2)*cs[R+1]/2+p*(p+2)*cs[R+2]
                     -p*(p+1)*cs[R+3]/2)
                z += (1 if k == 0 else 2)*v*(a-mp.j*u/mp.sin(om))/mp.pi
            vals.append(z)
        Zd, Ze = vals
        U1 = (Ze-mp.exp(-mp.j*t*om)*Zd)/(2*mp.j*mp.sin(t*om)*H(om))
        U2 = U1-Zd/H(om)
        coeff.append((om, weight*U1, weight*U2))
    errors = []
    for n in range(-R, R+1):
        a, c = 0, 0
        for om, m, r in coeff:
            wave = mp.exp(mp.j*n*om)*H(om)
            shift = mp.exp(mp.j*t*om)
            a += (wave*(m-r)).real
            c += (wave*(shift*m-r/shift)).real
        errors.extend([abs(a-d[n]), abs(c-e[n])])
    relative = max(errors)/q**R
    check(relative < mp.mpf("1e-33"), ("lift samples", relative))
    deriv = mp.fsum(-w*H(w)*m.imag for w, m, _ in coeff)
    return dict(B=fmt(B), t=fmt(t), R=R, pattern=pattern,
                max_error_over_qR=mp.nstr(relative, 4),
                deriv_over_qR_minus_logR=fmt(deriv/q**R-mp.log(R)))


def carrier(B, t, R):
    # Unscaled increment for A(z)=(1-z^2)^5 and C=A.
    # This checks the normalization, not physical feasibility at finite R.
    b, h, q = form(B, t)
    l = 2/b
    th0 = 2*mp.asin(mp.sqrt((l*l*b*b-1)/(b*b*(l*l-1))))
    om0 = 2*mp.asin(b*mp.sin(th0/2))
    vel = b*mp.cos(th0/2)/mp.cos(om0/2)
    bend = b*h*h*mp.sin(th0/2)/(2*mp.cos(om0/2)**3)
    spec = lambda w: (mp.exp(-mp.j*t*w)-1)/(H(w)*mp.sin(w)*mp.sin(t*w))
    fm = lambda th: (1-mp.exp(2*mp.j*th))**5
    phi = th0-l*om0
    gamma = (mp.exp(mp.j*mp.pi/4)/mp.sqrt(2*mp.pi*l*bend)
             * spec(om0)*fm(th0))
    raw, grad = 0, 0
    for th, om, wt in angular(B, t):
        z = 2*mp.sqrt(R)/mp.pi*(mp.exp(mp.j*R*th)*fm(th)).real*spec(om)*wt
        raw += (mp.exp(-mp.j*R*l*om)*z).real
        grad -= om*H(om)*z.imag
    predicted = 2*(mp.exp(mp.j*R*phi)*gamma).real
    return dict(R=R, derivative_ratio=fmt((-1)**R*grad/q**R/(mp.sqrt(mp.pi/h)*fm0(q))),
                raw_shape_error=fmt(abs(raw-predicted)/(2*abs(gamma))))


def fm0(q):
    return (1-q*q)**5


def main():
    check(sys.argv[1:] in ([], ["--record"]), "usage: verify.py [--record]")
    with mp.workdps(PREC):
        cases = [(mp.mpf("0.6"), mp.mpf("0.2"), "low"),
                 (mp.mpf("1.4"), mp.mpf("0.5"), "mid"),
                 (2*mp.atan(2), mp.mpf("0.5"), "transition"),
                 (mp.mpf("2.6"), mp.mpf("0.5"), "interior"),
                 (mp.mpf("2.9"), mp.mpf("0.2"), "interior_small_step")]
        c = [constants(*case) for case in cases]
        lifts = [lift(*cases[1][:2], r, "alternating") for r in (4, 10, 20, 32)]
        lifts.append(lift(*cases[1][:2], 12, "mixed"))
        waves = [carrier(mp.mpf("2.3"), mp.mpf("0.4"), r) for r in (12, 24, 48, 80)]
    output = dict(precision=PREC, constants=c, lifts=lifts, carrier=waves)
    if sys.argv[1:]:
        with OUT.open("xb") as stream:
            stream.write((json.dumps(output, indent=2)+"\n").encode())
    prior = json.loads(OUT.read_text(encoding="utf-8"))
    for result in (prior, output):
        for row in result["constants"]:
            check(float(row.pop("relative_crosscheck")) < 1e-24, "constant")
            check(float(row.pop("root_equation_error")) < 1e-20, "root")
        for row in result["lifts"]:
            check(float(row.pop("max_error_over_qR")) < 1e-33, "lift")
    check(prior == output, "changed record")
    print("5 constants, 5 lifts, 4 carrier checks OK")


if __name__ == "__main__":
    main()
