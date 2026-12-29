"""Closed-form stationary controls for R326. All lengths in mm. No project data."""
from itertools import product
from math import erf, inf, isclose, pi, sqrt
from statistics import NormalDist


def normal_bins():
    """q iid N(0,1), w=second difference, z=w/sqrt(6), n=forward difference.

    n|z ~ N(c*z,1/2), c=sqrt(3/2). Integrate the folded normal mean
    and conditional second moment over each normal |z| bin of mass 1/4.
    """
    n = NormalDist()
    a = 0.
    c = sqrt(1.5)
    for k in range(1, 5):
        b = n.inv_cdf(.5+k/8) if k < 4 else inf
        p = 2*(n.cdf(b)-n.cdf(a))
        end = b*n.pdf(b) if k < 4 else 0.
        second = 2+3*(a*n.pdf(a)-end)/p
        mean_abs = 2*(2*(n.cdf(2*b)-n.cdf(2*a))/sqrt(pi)
                      + c*(n.pdf(a)*erf(c*a)-n.pdf(b)*erf(c*b)))/p
        yield k, p, mean_abs, second
        a = b


def independent_bins():
    """Ordered quartile limits of an iid sign model with infinitesimal continuous jitter.

    Each of the eight equiprobable triples has two equally likely jitter signs.
    Ties at the first and third cuts split by this sign. The middle cut is zero.
    """
    groups = [[] for _ in range(4)]
    for left, here, right, jitter in product((-1, 1), repeat=4):
        w, x = left-2*here+right, right-here
        i = sum((w > cut or (w == cut and jitter > 0)) for cut in (-2, 0, 2))
        groups[i].append(x)
    for k, g in enumerate(groups, 1):
        if len(g) != 4:
            raise ValueError(g)
        r = sum(abs(1-x) for x in g)/4
        p = sum(abs(x) for x in g)/4
        yield k, r, p, sum(2*x-1 for x in g)/4


def main():
    bins = list(normal_bins())
    if not (isclose(sum(p*a for _, p, a, _ in bins), 2/sqrt(pi)) and
            isclose(sum(p*v for _, p, _, v in bins), 2.)):
        raise ValueError("stationary moments")
    print("Gaussian: bin Eabs_n E_n2 observed_deltaK_shared true_deltaK_shared")
    for k, p, a, v in bins:
        print(k, *(round(x, 6) for x in (a, v, .75*v, -.25*v)))
    print("Independent sign+jitter limit: bin raw_MAE pc_MAE observed_deltaK")
    for row in independent_bins():
        print(*row)


if __name__ == "__main__":
    main()
