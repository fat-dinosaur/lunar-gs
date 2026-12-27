"""R173. Hand-built examples only. No images, files, RNG, or third-party modules."""
from math import sqrt, hypot, acos, pi, isclose
from statistics import NormalDist

N = NormalDist()
cdf = N.cdf
sf = lambda x: cdf(-x)
alpha = 0.05
c = N.inv_cdf(1 - alpha)


def require(name, value, expected=None):
    if expected is not None and not isclose(value, expected, abs_tol=1e-12):
        raise ValueError((name, value, expected))
    print(f"{name:38} {value:.12f}")


def footprint(shift):
    # R169 note, lines 33-75. Only integer coordinates of the artificial example.
    return [{(x+shift+dx, y+dy) for dx in (0, 1) for dy in (0, 1)}
            for x, y in ((0, 0), (10, 0), (0, 10))]


def check_interface():
    for shift in (-7, 4, 5):
        t1, t2, v1, v2 = map(footprint, (0, shift, 3, shift+3))
        blocks = (t1, t2, v1, v2)
        for i, x in enumerate(blocks):
            if len(set.union(*x)) != 12:
                raise ValueError("intra-block dependence")
            for j in range(i+1, len(blocks)):
                if (i, j) != (1, 2) and set.union(*x) & set.union(*blocks[j]):
                    raise ValueError((shift, i, j))
        k = [[len(x & y)/4 for y in v1] for x in t2]
        for i in range(3):
            for j in range(3):
                expected = float(shift == -7 and i == 1 and j == 0)
                expected += 0.5 * (shift == 4 and i == j)
                if k[i][j] != expected:
                    raise ValueError((shift, i, j))
        tr = sum(k[i][i] for i in range(3)) - sum(map(sum, k))/3
        require(f"R169 B centered trace at {shift}", tr, {-7: -1/3, 4: 1, 5: 0}[shift])


def run():
    check_interface()
    q = sf(c)
    require("fixed reversed-score rule", 1.25 * q, 0.0625)
    require("sign-only supremum, zero mean", 1.5 * q, 0.075)
    require("linear-input supremum", 2*q-q*q, 0.0975)
    require("fixed score rule, nuisance = 1", q*(1+cdf(1)/2))

    # Half-interval construction for 19 simulated ranks.
    n = 19
    require("independent ranks", 1 / (n+1), alpha)
    require("prob. table size exceeds 0.05", (1-alpha)**n)
    a = 0.5**(1/n)
    bad = 1 - n*a/(n+1) - 0.5**n/(n+1)
    primitive = lambda v: 2 * (v**n - n*v**(n+1)/(n+1))
    require("only pairwise independence", bad, 0.5**n + primitive(a) - primitive(0.5))

    # Two pixels, u=(1,-1)/sqrt(2), v=4u. Quantizer step = 3.2.
    h = 3.2
    b = h / sqrt(2)
    margin = h/sqrt(2) - b/4
    require("one-step margin, wrong units", margin)
    p = sf(h/2)
    lower = 2*p*(1-2*p)
    require("wrong units, null lower bound", lower)

    # Rounded inputs to A=(1000,1), true P hides u=(-1,1000)/norm.
    k = 1000
    delta = 0.005
    err = (1+k)*delta
    validation_min = (k*1.7 - 2 - 2*err)/hypot(k, 1)
    leak = 2*(sf(1.7)-sf(3))*(1-2*sf(2))
    require("rounded A, validation floor", validation_min)
    require("rounded A, null lower bound", leak)

    # Invalid data-selected row among 1000 independent scale coordinates.
    gamma = 0.01
    z = N.inv_cdf((1+gamma)/2)
    c2 = N.inv_cdf(1-alpha+gamma)
    prob = 1-(1-2*(cdf(z/2)-0.5))**1000
    variance_bad = prob*sf(c2/2)
    require("adaptive D, null lower bound", variance_bad)

    # Observed-direction null vs bilinear latent null.
    observed = sf(c+5)/2
    latent = (sf(c-5)+sf(c+5))/2
    require("observed-direction joint error", observed)
    require("latent misuse, joint error", latent)
    eps = 1e-4
    require("visible width", eps/sqrt(2*pi))
    require("tail excess at c=0", acos(1-eps)/(2*pi))
    if not (min(bad, lower, leak, variance_bad, latent) > alpha > observed
            and min(margin, validation_min) > c and 3+delta < k*delta):
        raise ValueError("counterexample inequalities fail")


if __name__ == "__main__":
    run()
