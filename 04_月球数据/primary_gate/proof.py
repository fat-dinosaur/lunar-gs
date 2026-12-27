"""Continuous support of a frozen table, separated from the SPICE spot checks."""
from pathlib import Path
import sys
import numpy as np

from bounds import I, dot, basis, times, plus, R, E, N, H, D0, D, DE, DN

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repeat_projection import pair
from repeat_projection._source import geometry as geo


def require(value, msg):
    if not np.all(value):
        raise ValueError(msg)


def linear(row, displacement):
    return row[0]+dot(row[1:], displacement)


def rho(c, sample):
    t = (sample+1.-c.bore)*c.pitch
    require((1.-c.k*t*t).l > 0, "unreviewed distortion branch")
    return t/(c.f*(1.+c.k*t*t))


def endpoints(c):
    return I(c.span[0]-.5)+I(6401.)/100, I(c.span[1]-.5)-I(6401.)/100


def qbox(c):
    # Keep radial, horizontal terms separate for cancellation in the scan coordinate.
    q0 = plus(times(D0, R), -c._p0)
    scale = 1.+H/R

    def evaluate(row):
        return (linear(row, q0)+H*dot(row[1:], D0)
                + scale*(E*dot(row[1:], DE)+N*dot(row[1:], DN)))

    return evaluate


def matrix(c, v):
    j = c._index(v)
    a, b = I(c.knots[j]), I(c.knots[j+1])
    t = (I(v)-a)/(b-a)
    return tuple(I(z[:, j]) + t*(I(z[:, j+1])-I(z[:, j])) for z in c._m)


class Certificate:
    def __init__(self, c):
        self.c = c
        check = self.check = {}
        require(c.site == "primary", "site")
        meta = geo.SOURCE["sites"][c.site]
        require(meta["center"] == [291.2747045, -50.8045453] and meta["latitude"] == -50.94,
                "coordinates")
        require(c.f > 0 and c.k > 0 and c.pitch != 0, "optics")
        self.flip = int(np.sign(c.pitch))
        lo, hi = endpoints(c)
        self.thresh = rho(c, lo), rho(c, hi)
        # Enclose the ordinate of every admissible column, not just the endpoints.
        r = I(*sorted((float(lo.l), float(hi.u))))
        ratios = rho(c, r)
        check["rho"] = ratios.extent()
        evaluate = qbox(c)
        f, g, z = (I(a) for a in c._m)
        p, q, w = [a[:, 1:]-a[:, :-1] for a in (f, g, z)]
        df, dg, dz = map(evaluate, (p, q, w))
        self.slope = (df/(I(c.knots[1:])-I(c.knots[:-1]))).hull()
        self.trend = self.slope.sign()
        check["scan_slope"] = self.slope.extent()
        # Use dyadic row margins stronger than 64.01 pixels.
        a, b = -.5+65., c.nl-.5-65.
        ends = evaluate(matrix(c, np.array([a, b]))[0])*self.trend
        check["scan_ends"] = [ends[i].extent() for i in (0, 1)]
        require(ends.u[0] < 0 < ends.l[1], "scan not bracketed")
        check["front_m"] = evaluate(z).extent()
        require(check["front_m"][0] > 0, "back face")
        # Observer is also linearly interpolated between the same two rows.
        near = dot(c._obs.T, D) - (R+H)
        check["near_m"] = near.extent()
        require(near.l.min() > 0., "far side")
        self.bg, self.bz = (dg/df).hull(), (dz/df).hull()
        beta = ((dg-ratios*dz)/df).hull()
        check["secant"] = beta.extent()
        col, line = {}, {}
        for key, basis_row in zip(("east", "north", "height"), (DE, DN, D)):
            # Horizontal rates omit the positive (R+h)/R factor.
            fx, gx, zx = [dot(a[1:], basis_row) for a in (f, g, z)]
            col[key] = ((gx-ratios*zx-beta*fx)*self.flip).hull()
            line[key] = (-fx/self.slope).hull()
        check["column_derivatives"] = {k: v.extent() for k, v in col.items()}
        check["line_derivatives"] = {k: v.extent() for k, v in line.items()}
        self.col, self.line = col, line
        self.hsign = col["height"].sign()
        require((col["east"].sign(), col["north"].sign()) == (-1, 1), "column variation")
        require((line["east"].sign(), line["north"].sign()) == (1, 1), "line variation")
        require(c.knots[0] == -.5 and c.knots[-1] == c.nl-.5 and
                np.all(np.diff(c.knots) > 0.), "knot order")

    def values(self, east, north, height):
        """Enclose line, Y, Z at the real root using a trial line, not its accuracy."""
        east, north, height = np.broadcast_arrays(east, north, height)
        radial = basis(east, north)[0]
        displacement = plus(times(radial, R+I(height)), -self.c._p0)
        xyz = geo.world(*geo.coordinates("primary", east, north), height)
        v = self.c._solve(xyz.reshape(-1, 3))[1].reshape(east.shape)
        require((v >= -.5) & (v <= self.c.nl-.5), "invalid trial")
        x, y, z = [linear(a, displacement) for a in matrix(self.c, v)]
        line, g, depth = I(v)-x/self.slope, y-self.bg*x, z-self.bz*x
        require(depth.l > 0, "depth uncertainty")
        return line, g, depth

    def image(self, east, north, height):
        v, y, z = self.values(east, north, height)
        x = self.c.f*y/z
        sample = 2*x/(1.+(1.-4.*self.c.k*x*x).sqrt())/self.c.pitch + self.c.bore - 1.
        return sample, v

    def support(self, half, center, thresholds=None):
        """Largest contiguous supported quarter-metre ticks, each side straddled."""
        half, center = np.broadcast_arrays(half, center)
        thresholds = self.thresh if thresholds is None else thresholds
        # At growing |h|, only one of the two threshold inequalities can get worse.
        # For positive W' and h < 0, it is the left one. Orient both to positive=inside.
        def side(direction):
            left = direction*self.hsign < 0
            r = thresholds[0 if left else 1]
            a = 1 if left else -1
            def inside(tick):
                _, y, z = self.values(a*half, center-a*half, direction*tick*.25)
                bound = self.flip*a*(y-r*z)
                require((bound.l > 0) | (bound.u < 0), "uncertain tick")
                return bound.l > 0

            low, high = np.zeros(half.shape, int), np.full(half.shape, 44000)
            require(inside(low), "zero fails")
            require(~inside(high), "expected endpoint failure not established")
            while np.any(high-low > 1):
                mid = (low+high)//2
                ok = inside(mid)
                low, high = np.where(ok, mid, low), np.where(ok, high, mid)
            require(inside(low) & ~inside(high), "cannot straddle")
            return direction*low*.25
        return side(-1), side(1)

    def rectangle(self, half, center, low, high):
        """Use only on a proven column-supported h interval. Return inclusive bounds."""
        half, center, low, high = np.broadcast_arrays(half, center, low, high)
        require(low <= high, "reversed heights")
        e = np.stack([half, -half, -half, -half, half, half])
        n = np.stack([center-half, center+half, center-half, center-half, center+half, center+half])
        a, b = (low, high) if self.hsign > 0 else (high, low)
        u, v = self.image(e, n, np.stack([a, b, low, high, low, high]))
        return (u.l[0], u.u[1], np.minimum(v.l[2], v.l[3]), np.maximum(v.u[4], v.u[5]))



if __name__ == "__main__":
    for epoch in "AB":
        with pair("primary", epoch) as cameras:
            for cam in cameras.values():
                print(cam.pid, Certificate(cam).check)
