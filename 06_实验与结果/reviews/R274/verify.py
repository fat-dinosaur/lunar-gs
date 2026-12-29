"""R274: rational checks of row locks, whole-box constraints and trace constants."""
from fractions import Fraction as F
import json
from math import isqrt, ceil
from pathlib import Path
import sys


def need(ok, message):
    if not ok:
        raise ArithmeticError(message)


def root_bounds(n, scale=10**30):
    a = isqrt(n*scale*scale)
    return F(a, scale), F(a+1, scale)


def fmt(x, digits=12, upper=False):
    mul = 10**digits
    z = ceil(x*mul) if upper else (x*mul).__floor__()
    sign = "-" if z < 0 else ""
    a, b = divmod(abs(z), mul)
    return f"{sign}{a}.{b:0{digits}d}"


S, T = root_bounds(2)
D, E = 1/(7+4*T), 1/(7+4*S)


def verify_constants():
    # The exact expressions for k=1 vanish by definition of delta.
    need(D > F(79, 1000), "delta")
    need((16+4*root_bounds(6)[0])*D > 2, "k=2")
    need(3*(1+D) > 3 and 1+D > 12*E, "monotonicity in k=2")
    need(F("1.46")**2 < 2*(1+D) and F(".28")**2 < D, "sqrt floors")
    pos = 4*D+2*F("1.46")*F("1.28")-14/root_bounds(12)[0]
    need(pos > 0, "k>=3")
    u = S/2
    v = 1+u
    derivative = (2*u-E*(4+6*T/2))*v*v
    cube = (1+D)**2*v**3-(1-D)**2*(1+(1+T)**3)/2
    c = derivative+cube
    need(c > F("1.62"), "critical sign")
    return dict(theta=[fmt(1+D, 18), fmt(1+E, 18, True)], large_k_floor=fmt(pos),
                critical_coefficient_floor=fmt(c))


def affine(a):
    return len(a) == 3 and a[0]+a[2] == 2*a[1]


def model(k):
    p = 10**k
    u = F(isqrt((p*p)//2)+1, p)
    e = (2*u*u-1)/(2*(1+u)*(1+2*u))
    need(e > 0 and u*u > F(1, 2), "approach direction")
    H = tuple(e*(1+i*u) for i in range(3))
    L = tuple(v/(1+2*v) for v in H)
    need(H[2]-L[2] == 2*(H[1]-L[1]), "contact")
    worlds = H, (L[0], (L[0]+H[2])/2, H[2]), (H[0], L[1], L[2])
    for w in worlds:
        need(affine(w) and min(w)>0, "truth")
    for i in range(3):
        vals = [w[i] for w in worlds]
        need(min(vals) == L[i] and max(vals) == H[i] and 1/L[i]-1/H[i] == 2, "width")
    first = (L[0], (L[0]+L[2])/2, L[2])
    d = H[1]-first[1]
    need(affine(first) and min(first)>0 and d>0, "old")
    return e, u, H, L, worlds, first, d


def test(k, theta, endpoint):
    e, u, H, L, worlds, first, d = model(k)
    last = ceil(1/(e*e if endpoint else e))
    old = lambda i, j: first[i]+j*d
    need(old(0, 0) == worlds[1][0] and old(1, 1) == H[1] and old(2, 0) == worlds[2][2],
         "locks")
    all_bounds = [old(i,j) for i in range(3) for j in (0, last)] + [q for w in worlds for q in w]
    qmin, qmax = min(all_bounds), max(all_bounds)
    ratio = qmax/qmin
    if k == 1:  # extra direct checks only for the first rational example
        for j in range(last+1):
            need(affine([old(i,j) for i in range(3)]), "old row")
            for i in range(3):
                need(qmin <= old(i,j) <= qmax, "old box")
                independent = 1/H[i]+1
                for w in worlds:
                    need(abs(independent-1/w[i]) <= 1, "independent radius")
                    need((independent-1/w[i])**2 <= (1/old(i,j)-1/w[i])**2+1, "protection")
                    need(1/qmax <= independent <= 1/qmin, "action box")
    low = H[1]/(1+theta*H[1])
    cap = [L[i]/(1-theta*L[i]) for i in (0,2)]
    need(max(L)*theta<1, "positive denominators")
    row_slope = low-sum(cap)/2
    need(row_slope > 0, "row certificate")
    last_gap = 1/L[1]-1/(low+(last-1)*row_slope)
    need(last_gap > 1, "separation")
    return dict(k=k, u=str(u), e=str(e), last=last, kappa_upper=fmt(ratio, upper=True),
                row_scaled_lower=fmt(row_slope/(e**(3 if endpoint else 2))),
                R_lower=fmt(last_gap), R_over_kappa_lower=fmt(last_gap/ratio),
                eR_lower=fmt(e*last_gap), direct=(k == 1))


def run():
    cases = [("1", F(1)), ("1.05", F("1.05")), ("critical", 1+E)]
    return dict(constants=verify_constants(), critical_proxy=str(1+E),
                cases={name:[test(k, t, name=="critical") for k in range(1,8)] for name,t in cases})


if __name__ == "__main__":
    text = json.dumps(run(), sort_keys=True, indent=2)+"\n"
    path = Path(__file__).with_name("checks.json")
    if sys.argv[1:] == ["--create"]:
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create once or no arguments to verify")
    need(path.read_text(encoding="ascii")==text, "archive mismatch")
    print("R274: constants and 21 rational witnesses verified")
