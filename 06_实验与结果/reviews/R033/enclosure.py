"""P1 盘均值的整数区间包络。所有区间端点单位为 2**(-P)，无浮点超越函数。"""
from fractions import Fraction
from math import isqrt

P = 144
U = 1 << P
R = 5*U//2
S = 3*U//2


class I:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = lo
        self.hi = lo if hi is None else hi
        if self.lo > self.hi:
            raise ArithmeticError("区间倒置")

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, b):
        return I(self.lo+b.lo, self.hi+b.hi)

    def __sub__(self, b):
        return I(self.lo-b.hi, self.hi-b.lo)

    def __mul__(self, b):
        if type(b) is int:
            return I(self.lo*b, self.hi*b) if b >= 0 else I(self.hi*b, self.lo*b)
        a, c, d, e = self.lo, self.hi, b.lo, b.hi
        prod = (a*d, a*e, c*d, c*e)
        return I(min(prod) >> P, -(-max(prod) >> P))

    def __truediv__(self, b):
        if type(b) is int and b > 0:
            return I(self.lo//b, -(-self.hi//b))
        if b.lo <= 0:
            raise ArithmeticError("除数未证为正")
        return I((self.lo*U)//(b.hi if self.lo >= 0 else b.lo),
                 -((-self.hi*U)//(b.lo if self.hi >= 0 else b.hi)))

    def __abs__(self):
        return I(max(0, self.lo, -self.hi), max(self.hi, -self.lo))

    def sqrt(self):
        return I(isqrt(self.lo*U), isqrt(self.hi*U)+1)


def exact(q):
    n, d = q.as_integer_ratio()
    z, rem = divmod(n*U, d)
    if rem:
        raise ArithmeticError("坐标或高度超出定点表示")
    return z


def atan_small(a):
    """对 |x|<=1/2 用 64 项交错级数和首个遗漏项向外包络，最后用单调性。"""
    def pos(t):
        if not 0 <= t <= U//2:
            raise ArithmeticError("超出反正切小角范围")
        sq = t*t
        p = q = t
        lo = hi = 0
        for j in range(64):
            denom = 2*j+1
            if j % 2:
                lo -= -(-q//denom)
                hi -= p//denom
            else:
                lo += p//denom
                hi += -(-q//denom)
            p = p*sq >> (2*P)
            q = -((-q*sq) >> (2*P))
            if q <= 1:
                break
        return I(lo-q, hi+q)

    def at(t):
        return pos(t) if t >= 0 else -pos(-t)
    return I(at(a.lo).lo, at(a.hi).hi)


PI = atan_small(I(U)/5)*16-atan_small(I(U)/239)*4
MASS = PI*25/4
ZERO = I(0)
EMPTY = (ZERO, ZERO, ZERO)


def edge(a, b):
    """有向边的面积及两个一阶矩。根按段参数精确截到 [0,1] 后外包。"""
    x, y = a
    dx, dy = b[0]-x, b[1]-y
    length = dx*dx+dy*dy
    cross = x*dy-y*dx
    if not cross:
        return EMPTY
    det = R*R*length-cross*cross
    start, end = (I(x), I(y)), (I(b[0]), I(b[1]))

    def arc(u, v):
        p, q = u
        r, s = v
        h = (p*p+q*q).sqrt()
        k = (r*r+s*s).sqrt()
        angle = atan_small((p*s-q*r)/(h*k+p*r+q*s))*2
        return angle*25/8, (s/k-q/h)*125/24, (p/h-r/k)*125/24

    if det <= 0:
        return arc(start, end)
    off = -(x*dx+y*dy)
    z = isqrt(det)
    up = z+int(z*z != det)

    def between(t):
        return min(length, max(0, t))

    def cut(l, h):
        def coordinate(p, v):
            low, high = sorted((v*l, v*h))
            return I(p+low//length, p-(-high//length))
        return coordinate(x, dx), coordinate(y, dy)

    l1, h1 = between(off-up), between(off-z)
    l2, h2 = between(off+z), between(off+up)
    if h2 == 0 or l1 == length:
        return arc(start, end)
    left = cut(l1, h1)
    right = cut(l2, h2)
    p, q = left
    r, s = right
    area2 = p*s-q*r
    inside = (area2/2, (p+r)*area2/6, (q+s)*area2/6)
    before = arc(start, left) if h1 else EMPTY
    after = arc(right, end) if l2 < length else EMPTY
    return tuple(u+v+w for u, v, w in zip(before, inside, after))


def disc(fields, mask, center):
    """两张 129×129 已签二进制面在精确中心处的均值区间，另给出平移误差用局部值域。"""
    x, y = map(exact, center)
    margin = R + U//100_000_000 + 1
    if max(abs(x), abs(y))+margin >= 64*S:
        raise ArithmeticError("碰到边界")
    cache = {}
    mass = ZERO
    values = [ZERO for _ in fields]
    ranges = [[] for _ in fields]

    def indices(t):
        return range((t-margin)//S, (t+margin)//S+1)

    def segment(a, b):
        if (b, a) in cache:
            return tuple(-m for m in cache[b, a])
        result = edge(a, b)
        cache[a, b] = result
        return result

    for j in indices(y):
        for i in indices(x):
            u, v = i*S-x, j*S-y
            distance2 = max(u, -u-S, 0)**2+max(v, -v-S, 0)**2
            if distance2 > margin**2:
                continue
            ids = ((64+j, 64+i), (64+j, 65+i), (65+j, 65+i), (65+j, 64+i))
            if not all(mask[idx] for idx in ids):
                raise ArithmeticError("盘及安全余量触及共同缺格")
            heights = []
            for field, part in zip(fields, ranges):
                z = [exact(float(field[idx])) for idx in ids]
                part.extend(z)
                heights.append(z)
            if distance2 >= R*R:
                continue
            corners = [(u, v), (u+S, v), (u+S, v+S), (u, v+S)]
            for order in ((0, 1, 2), (0, 2, 3)):
                a, b, c = (corners[k] for k in order)
                parts = segment(a, b), segment(b, c), segment(c, a)
                area, east, south = (m+n+p for m, n, p in zip(*parts))
                mass = mass+area
                ex = (east-area*I(u))*2/3
                sy = (south-area*I(v))*2/3
                for n, (z0, z1, z2, z3) in enumerate(heights):
                    de, ds = (z1-z0, z2-z1) if order[1] == 1 else (z2-z3, z3-z0)
                    values[n] = values[n]+area*I(z0)+ex*I(de)+sy*I(ds)
    if mass.lo > MASS.hi or mass.hi < MASS.lo:
        raise ArithmeticError("区间盘面积不合")
    return [(s/MASS, Fraction(max(z)-min(z), U)) for s, z in zip(values, ranges)]
