"""R169 analytic references. Standard library only, no simulation inputs."""
from math import exp, fsum, pi, sqrt

# Entries give (case, B shift, A2 training, B2 training, B1 validation).
# Signal entries stand for zero, e, -e or the orthogonal direction f.
CASES = (
    ("cross", -7, "0", "0", "0"),
    ("aligned", 4, "0", "0", "0"),
    ("one", 5, "0", "0", "0"),
    ("A_only", 5, "e", "0", "0"),
    ("Q_only", 5, "0", "0", "e"),
    ("B_same", 5, "0", "e", "e"),
    ("B_flip", 5, "0", "e", "-e"),
    ("B_orth", 5, "0", "e", "f"),
    ("both_same", 5, "e", "e", "e"),
    ("both_flip", 5, "e", "e", "-e"),
)
METRICS = ("choose1", "V1", "V2", "selected", "fresh", "difference")


def circular_moment(m, rho, terms=48):
    """C_m(rho) and an analytic upper bound on the truncated positive tail."""
    assert m in (1, 2) and 0. <= rho < 1. and terms > 0
    term = m*pi*rho/8
    kept = []
    for k in range(terms):
        kept.append(term)
        term *= rho*rho*(k+1.+m/2)/(k+1.)*((k+.5)/(k+2.))**2
    return fsum(kept), term/(1.-rho*rho)


def harmonic(n, terms=24):
    """E cos(n theta), direction of N((1,0),I_2). Sum after factoring the first term."""
    assert type(n) is int and n >= 0
    if n == 0:
        return 1.
    # Leading coefficient 2^(-n/2) Gamma(1+n/2) / n! (without exp(-1/2)).
    prefactor = sqrt(pi/8) if n % 2 else 1.
    for j in range(n % 2, n, 2):
        prefactor /= 4*(j+1)
    term = 1.
    kept = []
    for j in range(terms):
        kept.append(term)
        term *= .5*(1.+n/2+j)/((j+1.)*(n+j+1.))
    return exp(-.5)*prefactor*fsum(kept)


def both(odd_max=25):
    """Selection probability and selected mean for co-directed unit signals."""
    h = [harmonic(i) for i in range(odd_max+2)]
    odd = range(1, odd_max+1, 2)
    p = .5-4./pi**2*fsum((h[n]/n)**2 for n in odd)
    mixed = .5*h[1]-2./pi**2*fsum(h[n]*(h[n-1]+h[n+1])/n**2 for n in odd)
    return p, h[1]*mixed


def reference(case):
    name, shift, a, b, c = case
    v1 = v2 = selected = 0.
    p = .5
    if shift == -7:
        selected = circular_moment(1, 2./3.)[0]/pi**2
    elif shift == 4:
        selected = -2.*circular_moment(2, .5)[0]/pi**2
    else:
        assert shift == 5
        sign = {"e": 1., "-e": -1., "0": 0., "f": 0.}[c]
        if a == "e":
            v1 = sign*harmonic(1)**2
        if a == b == "e":
            p, value = both()
            selected = sign*value
        elif b == "e":
            selected = -sign*2.*harmonic(1)**2/pi**2
        else:
            selected = p*v1
    fresh = p*v1+(1.-p)*v2
    return dict(zip(METRICS, (p, v1, v2, selected, fresh, selected-fresh), strict=True))


if __name__ == "__main__":
    print("C1, C2 with truncation bounds", circular_moment(1, 2./3.), circular_moment(2, .5))
    print("first harmonic", harmonic(1))
    for spec in CASES:
        print(spec[0], reference(spec))
