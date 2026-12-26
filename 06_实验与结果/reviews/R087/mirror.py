"""R087 extra tests for the reflected interpolation formula. Only synthetic values."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check87 import bank, num, fmt, mp, need, pi


def trial(h, r, alternating):
    # Values at 1,...,R, unit l-infinity budget. Compute all beta from exact sine rows.
    polys = bank(h, r)
    d = h.denominator**2-h.numerator**2
    v = [(-1)**(i % 2) if alternating else F((7*i+4) % 11-5, 5) for i in range(r)]
    beta, partial = [], F(0)
    for k in range(r):
        a = polys[k][k:]+[0, 0]
        coeffs = [F((-1)**((i+k) % 2)*(a[i]-a[i+2]), 2*d**k) for i in range(k+1)]
        partial += (2 if k else 1)*sum(t*x for t, x in zip(coeffs, v))
        beta.append(num(partial))
    z = num(h)
    b = mp.sqrt(1-z*z)
    q = (1-z)/(1+z)
    nodes = 2*r

    def integrand(theta):
        omega = 2*mp.asin(b*mp.sin(theta/2))
        den = pi*b*mp.sqrt(1-b*b*mp.sin(theta/2)**2)
        half = sum(c*mp.sin((r-k-mp.mpf("0.5"))*theta) for k, c in enumerate(beta))
        return omega, -2*mp.cos(r*theta)*half/den

    # At integers j <= R the integrand is an even trigonometric polynomial, degree <= 3R-1.
    samples = [integrand(pi*(i+mp.mpf("0.5"))/nodes) for i in range(nodes)]
    err = max(abs(pi/nodes*sum(mp.sin(j*w)*a for w, a in samples)-num(value))
              for j, value in enumerate(v, 1))
    need(err < mp.mpf("1e-55"), "interpolation mismatch")
    final = polys[-1]
    slope = sum(F((-1)**i*2*t, (i+1)*final[r])*x for i, (t, x) in enumerate(zip(final[r+1:], v)))
    # Transform to the angular variable at dense midpoint nodes, independently double the rule.
    # Also probe near the degenerate stationary scale. These are not global norm certificates.
    locations = [None, r/(2*b), r/b, r/b+mp.root(r, 3), 2*r/b, 5*r/b]

    def dense(n):
        rows = [integrand(pi*(i+mp.mpf("0.5"))/n) for i in range(n)]
        return [pi/n*sum((w if x is None else mp.sin(x*w))*a for w, a in rows) for x in locations]

    old, new = dense(384), dense(768)
    change = max(abs(x-y) for x, y in zip(old, new, strict=True))
    need(change < mp.mpf("1e-49"), "midpoint stability")
    return dict(h=str(h), R=r, pattern="alternating" if alternating else "mixed",
                sample_error=fmt(err), doubling_change=fmt(change),
                slope_minus_filter_times_R=fmt((new[0]-num(slope))*r),
                peak_probe_times_RqR=fmt(max(map(abs, new[1:]))*r*q**r))


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--write"]), "usage: mirror.py [--write]")
    items = [trial(h, r, alt) for h in (F(1, 5), F(1, 2), F(4, 5))
             for r in (1, 4, 12) for alt in (False, True)]
    data = (json.dumps(items, indent=2, sort_keys=True)+"\n").encode("ascii")
    target = Path(__file__).with_name("mirror.json")
    if sys.argv[1:] == ["--write"] and not target.exists():
        with target.open("xb") as f:
            f.write(data)
    need(target.read_bytes() == data, "mirror evidence mismatch")
    print(len(items), sha256(data).hexdigest())
