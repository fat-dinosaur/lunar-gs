"""Exploratory extensions for height intervals and continuous strip averages."""
from fractions import Fraction

from bounds import bounds
from closure import Model, integer, row


def from_bins(bins, edges, *, expansion_limit=100000):
    """Compile closed intervals [a,b] with constant cost c to integer vertices.

    Endpoints and edge limits must share an exact integer scale. Overlap means
    the cheapest covering bin can be selected. No hidden bin-identity couplings.
    """
    left = integer(expansion_limit)
    h, costs = [], []
    for intervals in bins:
        best = {}
        for interval in intervals:
            a, b, c = row(interval)
            if a > b or c < 0:
                raise ValueError("invalid closed height interval")
            left -= b-a+1
            if left < 0:
                raise ValueError("interval expansion limit exceeded")
            for z in range(a, b+1):
                best[z] = min(c, best.get(z, c))
        h.append(sorted(best))
        costs.append([best[z] for z in h[-1]])
    return Model(h, edges, costs)


def strip(heights, positions, slope, mass):
    """Sharp integral extrema for nonnegative constant density per 1D segment.

    Heights are finite candidate lists. Positions and slope in integer units.
    No global cost. The actual field is allowed to bend between adjacent samples.
    """
    x, L, mass = row(positions), integer(slope), row(mass)
    if (len(x) < 2 or len(x) != len(heights) or len(mass) != len(x)-1
            or L < 0 or min(mass) < 0 or sum(mass) == 0):
        raise ValueError("check segment mass, positions and slope")
    widths = [b-a for a, b in zip(x, x[1:])]
    if min(widths) <= 0:
        raise ValueError("positions must increase")
    rise = [L*d for d in widths]
    p = Model(heights, [(i, i+1, d) for i, d in enumerate(rise)])
    r = bounds(p, [1]*len(x))

    def value(witness, sign):
        z = witness.labels
        total = Fraction(0)
        for i, d in enumerate(rise):
            u, v = z[i:i+2]
            extra = Fraction(d*d-(u-v)**2, 4*d) if d else 0
            total += mass[i]*(Fraction(u+v, 2)+sign*extra)
        return total/sum(mass)

    return value(r.low, -1), value(r.high, 1)
