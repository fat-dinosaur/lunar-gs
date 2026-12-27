"""R230 enclosure of the same two finite quadrature models, independent of fit.py.

Angles and radiances are real-model enclosures. Floating point is used only
with a checked magnitude and an absolute allowance. See CERTIFICATE.md.
"""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAD = 1.e-13


def need(ok, message):
    if not ok:
        raise ArithmeticError(message)


class B:
    """Array of centres with one shared, nonnegative absolute radius."""
    def __init__(self, v, radius=0.):
        self.v = np.asarray(v, dtype=np.float64)
        self.mag = float(np.max(np.abs(self.v)))
        self.r = float(radius)
        need(self.mag <= 256 and 0 <= self.r < .01, "ball size")

    @staticmethod
    def exact(v):
        if isinstance(v, B):
            return v
        if isinstance(v, int):
            return B(v)
        raise TypeError("only exact small integers may be implicit")

    @staticmethod
    def enclose(v, radius):
        # The update to a radius uses fewer than 20 scalar operations, on
        # nonnegative terms except for a denominator explicitly bounded away from zero.
        return B(v, radius*1.000000000001 + PAD)

    def __neg__(self):
        return B(-self.v, self.r)

    def __add__(self, other):
        other = self.exact(other)
        return B.enclose(self.v + other.v, self.r + other.r)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self.exact(other))

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self.exact(other)
        return B.enclose(self.v * other.v,
                         self.mag*other.r + other.mag*self.r + self.r*other.r)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.exact(other)
        low = float(np.min(other.v)) - other.r - PAD
        need(low >= .01, "positive denominator")
        v = self.v / other.v
        mag = float(np.max(np.abs(v)))
        return B.enclose(v, (self.r + (mag+PAD)*other.r)/low)

    def sqrt(self):
        need(float(np.min(self.v)) > .02 + self.r, "square root")
        v = np.sqrt(self.v)
        need(float(np.min(v)) >= .1 and float(np.max(v)) <= 16, "sqrt proposal")
        # Bound the error via |v-sqrt(x)| = |v*v-x|/(v+sqrt(x)).
        resid = float(np.max(np.abs(v*v-self.v))) + 2*PAD
        return B.enclose(v, (resid+self.r)/float(np.min(v)))

    def sum_last(self):
        n = self.v.shape[-1]
        need(0 < n <= 25 and self.mag <= 4, "quadrature sum")
        return B.enclose(self.v.sum(axis=-1), n*(self.r+PAD))

    def sub(self, key):
        return B(self.v[key], self.r)

    def trig(self):
        # Reduce by a proposed integer multiple of pi/2. The branch and
        # reduced argument are checked, so no rounding-decision assumption is needed.
        m = np.rint(self.v * (2/np.pi)).astype(np.int64)
        t = self - B(m)*HALF_PI
        need(t.mag + t.r < .80, "trig range reduction")
        neg_t2 = -(t*t)
        st = s = t
        ct = c = B(1)
        for i in range(1, 9):
            st = st * neg_t2 * B(1/(2*i*(2*i+1)), 1.e-16)
            ct = ct * neg_t2 * B(1/(2*i*(2*i-1)), 1.e-16)
            s, c = s + st, c + ct
        r = max(s.r, c.r) + 1.e-14  # 0.8^18/18! < 3e-18.
        branch = m % 4
        return (B(np.choose(branch, (s.v, c.v, -s.v, -c.v)), r),
                B(np.choose(branch, (c.v, -s.v, -c.v, s.v)), r))

    def log(self):
        z = (self-1)/(self+1)
        need(z.mag + z.r < .5, "log range")
        z2, power, total = z*z, z, z
        for k in range(1, 20):
            power = power*z2
            total = total + power/(2*k+1)
        return B(2*total.v, 2*total.r+PAD)  # remaining terms < 3e-14


def stack(vals):
    return B(np.stack([x.v for x in vals]), max(x.r for x in vals))


def scalar_product(a, b):
    return a[0]*b[0]+a[1]*b[1]


def transform(pair):
    return tuple(scalar_product(row, pair) for row in BASIS)


def norm(pair):
    return scalar_product(pair, pair).sqrt()


def line(x):
    return tuple(B(float(f), 1.e-14) for f in x)


HALF_PI = B(1.5707963267948966, 1.e-15)
FREQ = HALF_PI/9
cfg = json.loads((ROOT/"R201/directions.json").read_bytes())
BASIS = [line(row) for row in cfg["basis"]]
A = [line(row) for row in cfg["view_shear"]]
VIEW = [transform(row) for row in A]
SUN = [line(row) for row in cfg["solar"]]
SUN_RATIO = [transform((x/z, y/z)) for x, y, z in SUN]
VERT = [line(row)[2] for row in cfg["views"]]
b = (A[0][0]-A[1][0], A[0][1]-A[1][1])
E = transform(tuple(v/norm(b) for v in b))
amp = B(4)/25/B(10).sqrt()
AMPS = (amp, 3*amp)
MATS = ("plain", "plus", "minus")
NAMES = ("true", "flat", "up4", "down4", "up8")
# Exact integral metres. Flat has no candidate slope response.
HEIGHTS = B(np.array([0, 0, 4, -4, 8])[:, None])
X = np.array([(x, y) for side in ((-64,-44,-20,0,20,44,64), (-54,-32,-10,10,32,54))
              for y in side for x in side])
CENTRES = transform((B(X[:,0]), B(X[:,1])))
KNOTS = B(np.arange(-8, 9)[:, None, None, None])/10


def upwards(x):
    return x.mag + x.r + PAD


def constants():
    # These are also the constants in the interpolation argument.
    for i in (0, 1):
        need(upwards(norm(VIEW[i])) < .41, "camera")
        need(upwards(norm(SUN_RATIO[i])) < 1.5, "sun")
    need(upwards(norm(E)) < 1.001 and upwards(norm(AMPS)) < .16001, "directions")
    need(upwards(FREQ) < .17454, "frequency")


def nodes(n):
    if n == 3:
        u = (B(3)/5).sqrt()/2
        x = [-u, B(0), u]
        w = [B(5)/18, B(4)/9, B(5)/18]
    elif n == 5:
        p = 2*(B(10)/7).sqrt()
        a, b0 = (5+p).sqrt()/6, (5-p).sqrt()/6
        # Weights (322 +/- 13 sqrt(70)) / 1800 on [-1/2,1/2].
        t = B(13)*B(70).sqrt()
        hi = (B(161)/2 + t/4)/225/2
        lo = (B(161)/2 - t/4)/225/2
        x = [-a, -b0, B(0), b0, a]
        w = [lo, hi, B(64)/225, hi, lo]
    else:
        raise ValueError(n)
    a, b0 = stack([s for s in x for _ in x]), stack([s for _ in x for s in x])
    return transform((a, b0)), stack([u*v for u in w for v in w])


def field(pair, i):
    """Enclose the exact unique intersection by the residual of any proposed root."""
    a, c = VIEW[i]
    x, y = AMPS
    t, r = pair
    guess = 0.
    for _ in range(4):
        l, m = t.v+a.v*guess, r.v+c.v*guess
        f = guess - x.v*np.sin(l) - y.v*np.sin(m)
        guess -= f / (1-a.v*x.v*np.cos(l)-c.v*y.v*np.cos(m))
    h = B(guess)
    sl, cl = (t+a*h).trig()
    sm, cm = (r+c*h).trig()
    # Contraction constant < .41 * .16001 < .07.
    distance = upwards(h-x*sl-y*sm)/.93 + PAD
    p = x*B(cl.v, cl.r+upwards(a)*distance+PAD)
    q = y*B(cm.v, cm.r+upwards(c)*distance+PAD)
    albedo = B(cl.v, cl.r+upwards(a)*distance+PAD)
    inc = 1-scalar_product(SUN_RATIO[i], (p, q))
    em = 1-scalar_product(VIEW[i], (p, q))
    s, v = SUN[i][2], VERT[i]
    return inc*(s+v)/(s*inc+v*em), albedo


def grids(j, n):
    """Return D(d) at all knots, shaped (17,5,85) for each of the 3 textures."""
    off, weight = nodes(n)
    phase = (4*HALF_PI*((5*j+1) % 13)/13, 4*HALF_PI*((7*j*j+3*j+2) % 17)/17)
    ang = [FREQ*t+p for t, p in zip(CENTRES, phase)]
    ripple = sum(r*x.trig()[0] for r, x in zip(AMPS, ang))/FREQ
    z = HEIGHTS + ripple*B(np.array([1, 0, 1, 1, 1])[:, None])

    def camera(i):
        ray = tuple(x.sub((slice(None), None)) + FREQ*(step-(z*a).sub((Ellipsis, None)))
                    for x, step, a in zip(ang, off, VIEW[i]))
        intrinsic = tuple(xx + FREQ*(HEIGHTS*a).sub((Ellipsis, None))
                          for xx, a in zip(ray, VIEW[i]))
        response, _ = field(intrinsic, i)
        unit = (response*weight).sum_last()
        unit.v[1, :] = 1.  # flat, exactly known
        truth = ray if i == 0 else tuple(xx + FREQ*(KNOTS-B(8)/5)*e for xx, e in zip(ray, E))
        intensity, cosine = field(truth, i)
        return unit.log(), intensity*weight, cosine*B(3)/25

    u, l, p = camera(0)
    v, r, q = camera(1)
    for mat, sign in zip(MATS, (0, 1, -1)):
        left, right = (l*(1+sign*p)).sum_last(), (r*(1+sign*q)).sum_last()
        yield mat, left.log()-u-right.log()+v
