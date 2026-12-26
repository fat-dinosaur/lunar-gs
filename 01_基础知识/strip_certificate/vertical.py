"""Sharp vertical refinement ONLY for the saturated-step, right-pixel example."""
from fractions import Fraction as F


def envelope(K):
    """Return exact mean endpoints and a maximizing continuous profile on [0,1].

    The observation is integral max(0,-h) = 1/2, the query cap is [-1,1].
    The profile is given by (y, h) knots and linear interpolation.
    """
    K = F(str(K))
    if K < 0:
        raise ValueError("negative vertical Lipschitz constant")
    half = F(1, 2)
    if K <= 1:
        return (-half, -half), [(F(0), -half), (F(1), -half)]
    n = half+half/K
    p = 1-n
    positive = K*p*p/2 if K*p <= 1 else p-half/K
    knots = sorted({F(0), n-1/K, n, min(F(1), n+1/K), F(1)})
    profile = [(y, min(F(1), max(F(-1), K*(y-n)))) for y in knots]
    return (-half, -half+positive), profile


def moments(profile):
    """Integrate signed lobes of any rational PWL profile, splitting zero crossings."""
    if profile[0][0] != 0 or profile[-1][0] != 1:
        raise ValueError("profile domain")
    neg = pos = lip = F(0)
    for (x, h), (y, k) in zip(profile, profile[1:]):
        if not (x < y and max(abs(h), abs(k)) <= 1):
            raise ValueError("profile outside support")
        lip = max(lip, abs(k-h)/(y-x))
        d = y-x
        if h*k < 0:
            pos += d*max(h, k)**2/(2*abs(k-h))
            neg += d*min(h, k)**2/(2*abs(k-h))
        elif h+k > 0:
            pos += d*(h+k)/2
        else:
            neg -= d*(h+k)/2
    return neg, pos, lip
