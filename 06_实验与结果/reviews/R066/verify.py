"""R066. Deterministic diagnostics in normalized pixel units. No external inputs."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[var] = "1"

from functools import lru_cache
import json
from pathlib import Path
import sys
from mpmath import mp

PATH = Path(__file__).with_name("results.json")
CASES = [
    ("0.35", 8, "0.125", (1, 0)),
    ("1.4", 1, "0.49", (-1, 0)),
    ("1.4", 12, "0.1", (3, -4)),
    ("1.4", 12, "0.000003814697265625", (3, -4)),
    ("2.9", 19, "0.49", (1, 1)),
    ("2.9", 19, "0.000003814697265625", (-1, 0)),
]


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def text(x):
    return mp.nstr(x, 16)


@lru_cache(None)
def quad(precision):
    with mp.workdps(precision):
        x, w = mp.gauss_quadrature(192, "legendre")
        return [(mp.pi*(u+1)/2, mp.pi*f/2) for u, f in zip(x, w)]


def transfer(x):
    return mp.exp(-9*x*x/32)*mp.sinc(x/2)


def parameters(B):
    s, c = mp.sin(B/2), mp.cos(B/2)
    b, r = s*s, mp.tan(B/4)**2
    W = 1/(s*c*mp.cos(B/4)*transfer(B))
    L = (1+4*mp.sqrt(2/c))*W
    return b, c, r, L


def upper(B, dim):
    b, c, r, _ = parameters(B)
    L = (mp.pi+mp.mpf(1)/4)/mp.sqrt(2)
    Kq = L/(2*mp.sin(L))
    Kp = Kq*mp.sqrt(2)*(mp.pi+mp.mpf(1)/4+3)*mp.exp(3/mp.sqrt(2))
    D = max(1, (2-b)/b, mp.sqrt(B*(4+16/b**2)))
    return dim*(Kp+4*Kq/3)*(72*D/(mp.sqrt(2*c)*(1-r**2)*(1-r)))**dim


def positive(B, N):
    """Integrate the series of 1/sqrt(1-r^2 y) against the Beta density."""
    b, c, r, _ = parameters(B)
    def term(j):
        n = N+j
        return mp.beta(n, mp.mpf(1)/2)*mp.hyp2f1(mp.mpf(1)/2, n, n+mp.mpf(1)/2, r*r)
    ans = mp.pi/b*r**N*(term(0)+r*term(1))
    g0 = 1/mp.sqrt(c)
    g1 = mp.diff(lambda z: (1+r*z)/mp.sqrt(1-r*r*z), 1)
    g2 = mp.diff(lambda z: (1+r*z)/mp.sqrt(1-r*r*z), 1, 2)
    remainder = ans*b/(mp.pi*r**N*mp.beta(N, mp.mpf(1)/2))-g0+g1/(2*N+1)
    require(0 < remainder < 3*g2/(2*(2*N+1)*(2*N+3)), "beta enclosure")
    return ans


def two_worlds(B, R, t, v):
    B, t = mp.mpf(B), mp.mpf(t)
    alpha = max(map(abs, v))/mp.sqrt(sum(x*x for x in v))
    h = t*alpha
    N = R+1
    b, c, r, L = parameters(B)
    lam = mp.sqrt(N)/(2*L)
    # At each integer evaluate both worlds separately on each frame. The finite
    # outer axis is redundant. Include both edges and the reflected positions.
    omega, coeff = [], []
    for theta, area in quad(mp.dps):
        w = 2*mp.asin(mp.sqrt(b)*mp.sin(theta/2))
        h0 = transfer(w)
        wh = (1-mp.cos(theta))/(mp.sin(w)*mp.cos(h*w/2)*h0)
        omega.append(w)
        coeff.append(lam*area*wh*mp.cos(N*theta))

    def optical(x):
        return mp.fsum(q*H*mp.sin(w*x) for w, q, H in zip(omega, coeff, optics))

    optics = list(map(transfer, omega))
    first = [optical(i-h/2) for i in range(-R, R+1)]
    second = [optical(i+h/2) for i in range(-R, R+1)]
    # Reflection of the first field gives the alternative world.
    mismatch = max(max(abs(x-y) for x, y in zip(a, b0[::-1]))
                   for a, b0 in ((first, first), (second, second)))
    raw = alpha*mp.fsum(q*H*w*mp.cos(h*w/2) for w, q, H in zip(omega, coeff, optics))
    exact = (-1)**N*alpha*lam*positive(B, N)
    relative = abs(raw/exact-1)
    lower = alpha*mp.pi**mp.mpf("1.5")*r/(2*b*L)
    bound = upper(B, 1 if v[1] == 0 else 2)
    normalized = abs(exact)/r**R
    require(lower <= normalized <= bound, "sandwich")
    require(relative < mp.mpf("1e-32") and mismatch < abs(exact)*mp.mpf("1e-32"),
            ("direct quadrature", R, relative, mismatch))
    return dict(B=text(B), R=R, t=text(t), direction_basis=list(v),
                rate=text(r), signed_derivative=text(exact), ratio_to_r_R=text(normalized),
                lower_constant=text(lower), upper_constant=text(bound),
                diagnostic_relative_error=mp.nstr(relative, 4),
                diagnostic_max_frame_error=mp.nstr(mismatch, 4))


def correction(B, N):
    B = mp.mpf(B)
    b, c, r, _ = parameters(B)
    j = positive(B, N)
    estimate = N*(j*b*mp.sqrt(c*N)/(mp.pi**mp.mpf("1.5")*r**N)-1)
    predicted = (3*c**2-1)/(16*c)
    return dict(B=text(B), N=N, scaled_correction=text(estimate), limit=text(predicted))


def main():
    require(sys.argv[1:] in ([], ["--record"]), "usage: verify.py [--record]")
    with mp.workdps(80):
        pairs = [two_worlds(*case) for case in CASES]
        terms = [correction(B, n) for B in ("0.35", "1.4", "2.9") for n in (32, 1024, 32768)]
        payload = dict(precision=mp.dps, gauss_nodes=192, pairs=pairs, secondary=terms)
    if sys.argv[1:]:
        with PATH.open("xb") as stream:
            stream.write((json.dumps(payload, indent=2)+"\n").encode())
    saved = json.loads(PATH.read_text(encoding="utf-8"))
    for data in (saved, payload):
        for row in data["pairs"]:
            require(abs(float(row.pop("diagnostic_relative_error"))) < 1e-32, "relative")
            require(abs(float(row.pop("diagnostic_max_frame_error"))/float(row["signed_derivative"]))
                    < 1e-32, "frame")
    require(payload == saved, "different record")
    print(len(pairs), "two-world quadratures and", len(terms), "second-term diagnostics OK")


if __name__ == "__main__":
    main()
