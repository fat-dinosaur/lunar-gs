"""Synthetic R101 tests. No project imports, solvers or measured data."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from mpmath import mp

mp.dps = 80
pi, j = mp.pi, mp.j


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fmt(x):
    return mp.nstr(x, 26)


def mean(f):
    return (2/pi)*mp.quad(f, [0, pi/4, pi/2])


def ratio(B, t, published):
    scale = mp.tan(B/2)
    c = scale*t
    w = lambda u: 2*mp.atan(scale*mp.sin(u))
    h = lambda x: mp.exp(-9*x*x/32)*mp.sinc(x/2)
    # Remove the concentrating kernel with the elementary arcsine integral.
    def reduced(r):
        def gap(u):
            a = c*mp.sin(u)
            b = mp.tan(t*w(u)/2)
            return (a*a-b*b)/((r*r+b*b)*(r*r+a*a))

        return (1+r)*(1/mp.sqrt(r*r+c*c)+r*mean(gap))-1

    def stationarity(lam):
        return mean(lambda u: (mp.cos(t*w(u))-lam)/((1-lam)**2+4*lam*mp.sin(t*w(u)/2)**2))

    if c <= 1:
        lam = mp.mpf(1)
        residual = None
        need((1/c-1)/2 >= 0, "boundary limit")
        log_ratio = mean(lambda u: mp.log(mp.cos(t*w(u)/2)))
    else:
        r = mp.findroot(reduced, (mp.mpf(".01"), mp.mpf(".25")), tol=mp.mpf("1e-55"))
        lam = (1-r)/(1+r)
        need(0 < lam < 1, "interior")
        residual = abs(stationarity(lam))
        need(residual < mp.mpf("1e-46"), "independent root residual")
        log_ratio = mean(lambda u: mp.log(mp.sin(t*w(u))/abs(mp.exp(j*t*w(u))-lam)))
    single = pi/2*mp.tan(B/4)*mp.exp(mean(lambda u: mp.log(h(w(u)))))
    Q = mp.exp(log_ratio)
    K = single*Q
    need(abs(K-mp.mpf(published)) <= mp.mpf("5e-9"), "R077 table")
    need(mp.mpf(5)/6 < Q < 1, "Q bound")
    # Cross-check direct Poisson measure and original angular mapping.
    b, q = mp.sin(B/2), mp.tan(B/4)**2

    def angular(x):
        v = 2*mp.asin(b*mp.sin(x/2))
        factor = mp.cos(t*v/2) if lam == 1 else mp.sin(t*v)/abs(mp.exp(j*t*v)-lam)
        return (1-q*q)/(1+2*q*mp.cos(x)+q*q)*mp.log(h(v)*factor)

    check = pi/2*mp.sqrt(q)*mp.exp(mp.quad(angular, [0, pi/2, pi])/pi)
    need(abs(check-K) < mp.mpf("1e-54"), "weight normalization")
    return dict(B=fmt(B), t=fmt(t), lam=fmt(lam), Q=fmt(Q), single=fmt(single), K=fmt(K),
                angular_abs=fmt(abs(check-K)), root_abs=fmt(residual) if residual is not None else None)


def synthetic(t):
    # At all six nodes below, sin(1/x) is nonzero. The whole passband contains
    # infinitely many zeros, accumulating at the flat origin. R = 4.
    xs = [mp.mpf(i)/100 for i in (28, 52, 81, 124, 185, 209)]
    h = lambda x: mp.exp(j*mp.mpf(".73")*x-1/mp.sqrt(abs(x)))*mp.sin(1/abs(x)) if x else 0
    s = list(map(mp.cos, xs))
    coeff = [1/mp.fprod(x-y for y in s if y != x) for x in s]
    coeff = [v/max(map(abs, coeff)) for v in coeff]
    f, g, optical, err = [], [], [], 0
    for x, a, u in zip(xs, s, coeff, strict=True):
        v = (a+mp.mpf(".25"))*u
        p = j*x*mp.exp(j*t*x/2)*mp.sinc(t*x/2)
        m = p.conjugate()
        d = mp.sin(x)*x*mp.sinc(t*x)
        z = (m*u-v)/d
        optical.append(z)
        f.append(z/h(x))
        g.append(z.conjugate()/h(x))
        err = max(err, abs(mp.re(j*mp.sin(x)*z)-u), abs(mp.re(j*mp.sin(x)*z*p)-v),
                  abs(p-m-2*j*x*mp.sinc(t*x)), abs(h(-x)-h(x).conjugate()))
    scale = 2*max(mp.fsum(map(abs, f)), mp.fsum(map(abs, g)))

    def value(weights, n):
        return mp.fsum(mp.re(c*h(x)*mp.exp(j*n*x)) for x, c in zip(xs, weights, strict=True))/scale

    first = max(abs(value(f, n)-value(g, n)) for n in range(-4, 5))
    second = max(abs(value(f, n+t)-value(g, n-t)) for n in range(-4, 5))
    naive = max(abs(value(f, n)-value([z.conjugate() for z in f], n)) for n in range(-4, 5))
    derivative = abs(mp.fsum(mp.re(j*x*c) for x, c in zip(xs, optical, strict=True)))/scale
    need(max(err, first, second) < mp.mpf("1e-68"), "two-frame synthesis")
    need(min(naive, derivative) > mp.mpf("1e-10"), "reflection test")
    return dict(t=fmt(t), max_algebra=fmt(err), first=fmt(first), second=fmt(second),
                naive_reflection=fmt(naive), derivative=fmt(derivative))


def run():
    boundary = 2*mp.atan(2)
    cases = [("0.6", "0.2", "0.22359014"), ("1.4", "0.5", "0.39235277"),
             (boundary, "0.5", "0.32001915"), ("2.6", "0.5", "0.22189056"),
             ("2.9", "0.2", "0.14486893")]
    need(mp.tan(boundary/2)/2 <= 1, "represent threshold from low side")
    ratios = [ratio(mp.mpf(B), mp.mpf(t), k) for B, t, k in cases]
    samples = [synthetic(mp.mpf(t)) for t in ("0.5", "0.125", "1e-55")]
    lower = 1/(1+mp.tan(pi/512))
    upper = mp.sqrt(mp.cos(pi/12))
    need(lower > upper, "stop-band counterexample")
    return dict(dps=mp.dps, R077=ratios, asymmetric=samples,
                counterexample=dict(lower=fmt(lower), upper=fmt(upper)))


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--write"]), "usage: check.py [--write]")
    data = (json.dumps(run(), indent=2, sort_keys=True)+"\n").encode("ascii")
    path = Path(__file__).with_name("examples.json")
    if sys.argv[1:] and not path.exists():
        with path.open("xb") as out:
            out.write(data)
    need(path.read_bytes() == data, "changed examples")
    print(sha256(data).hexdigest())
