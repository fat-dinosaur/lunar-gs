"""Check the shared-kernel counterexamples, distinct from the box-extrema engine."""
from math import exp, log
import numpy as np


def compose(z, b, low=.30):
    # All projected unfiltered covariances equal b_i I, standard depth sort.
    z, b = np.asarray(z, float), np.asarray(b, float)
    assert (b > 0).all()
    j = np.arange(len(z))
    q = (j[:, None]-j[None, :])**2/(b[:, None]+low)
    a = np.where(q <= 9, .96*np.exp(-.5*q), 0.)
    trans = np.ones(len(z))
    num, den = trans*0, trans*0
    for i in np.argsort(z):
        num += trans*a[i]*z[i]
        den += trans*a[i]
        trans *= 1-a[i]
    return num/den-z


def variance(a):
    return -.5/log(a/.96)-.30


def test():
    c = .96*exp(-1/.6)
    tiny = 1.e-10
    z = [2, 3, 2.4, 2.31]
    a = .09*.19/(.04*.6*.81)
    e0 = compose(z, [tiny, variance(.2), tiny, tiny])[0]
    e2 = compose(z, [tiny, variance(a), tiny, variance(.19)])[2]
    assert abs(e0) < .01 and abs(e2) < 1.e-12
    assert (.09*.18-.01)/(.04*.6*.82) > .31 and .04*.31 > .01
    print("two protected points, independent errors m", e0, e2)
    gap = 10+(1-c)/c*(9.6+.04*.95999*60)
    z = np.r_[0., -50., -50-gap-np.arange(13)*45]+2000
    assert 63 < gap < 64 and z[0]-z[13] < 609 and z[0]-z[14] > 653
    n = len(z)
    widths = np.full(n, tiny)
    fixed = compose(z, widths)
    assert abs(np.delete(fixed, 1)).max() < 10
    widths[0] = variance(.959995)
    flexible = compose(z, widths)
    assert abs(flexible[1]) < 10
    assert .96*(.95999/.96)**196 > .95
    assert 9.6+.04*(609+10) < 35
    assert .96*(.5/.96)**4 < .08 and .96*(.5/.96)**9 < .96*exp(-4.5)
    assert .04*.5*.92*.95*650 > 11
    print("g* mm", gap, "narrow excluding 1 mm", abs(np.delete(fixed, 1)).max(),
          "independent 1 mm", flexible[1], "broad sd px", np.sqrt(widths[0]))
    assert np.max(abs(compose(z, np.full(n, .285**2), low=.015625))) == 0
    vcrit = 1/(2*log(9.96))
    for d in (-1.e-4, 1.e-4):
        err = compose([2., 2.1], [vcrit+d-.015625, .285**2], low=.015625)[1]
        assert (abs(err) > .010) == (d > 0)
    print("two-layer critical variance px^2", vcrit, "joint OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    test()
