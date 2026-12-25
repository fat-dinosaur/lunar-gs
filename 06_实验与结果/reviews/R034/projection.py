"""独立求解中心足迹。复数与外包区间共用同一代数表达式。"""
import cmath
from math import ceil


class Point:
    @staticmethod
    def sqrt(x):
        return cmath.sqrt(x)

    @staticmethod
    def exp(x):
        return cmath.exp(x)

    @staticmethod
    def max(x, y):
        return x if x.real > y.real else y

    @staticmethod
    def radius(x):
        return ceil(x.real)

    @staticmethod
    def inside(u, radius):
        return 1-radius <= u.real < 16+radius

    @staticmethod
    def emits(alpha):
        return alpha.real >= 1/255

    @staticmethod
    def key(d):
        return d.real

    @staticmethod
    def check(x, y, d, f, alpha):
        assert d.real > .2 and max(abs(x.real), abs(y.real))*f.real < 1.3*32.5*d.real
        assert 0 <= alpha.real < .99


def kernels(s, phase, m, aa=False, ar=Point):
    # X/D、y/D 对世界 (x,y,z) 的偏导乘 D² 分别是
    # (H-z, 0, sH+x) 和 (-Vy, D, Uy)。
    r = ar.sqrt(1+s*s)
    f = 30*(1+s*s)
    u, v = 1/r, s/r
    vx, vy, vz = 529/400, 361/400, 9/400
    for index in range(82):
        x = (index % 41 - 20)/2 + phase
        z = m if index < 41 else 0
        y = .5 if index < 41 else -.5
        X, d = u*x + v*z, 30*r+v*x-u*z
        fac = f/(d*d)
        a, c = fac*(30-z), fac*(30*s+x)
        j, k, h = -fac*v*y, fac*d, fac*u*y
        xx = vx*a*a + vz*c*c
        xy = vx*a*j + vz*c*h
        yy = vx*j*j + vy*k*k + vz*h*h
        det0 = xx*yy-xy*xy
        xx, yy = xx+.3, yy+.3
        det = xx*yy-xy*xy
        # 以最大特征值的闭式表达确定半径
        root = ar.sqrt(ar.max((xx-yy)*(xx-yy)/4 + xy*xy, .1))
        radius = ar.radius(3*ar.sqrt((xx+yy)/2 + root))
        p, q = f*X/(d+1e-7), f*y/(d+1e-7)
        exponent = ((2*xy*p-xx*q)*q-yy*p*p)/(2*det)
        alpha = .18*ar.exp(exponent)
        if aa:
            alpha *= ar.sqrt(ar.max(det0/det, .000025))
        ar.check(X, y, d, f, alpha)
        if ar.inside(p, radius) and ar.inside(q, radius):
            yield d, index, alpha, x


def scan(s, phase, delta, aa, x_color):
    stack = sorted(kernels(s, phase, .37+delta+1e-20j, aa), key=lambda t: t[0].real)
    tile, active, contrib = [], [], []
    gap = min((b[0]-a[0]).real for a, b in zip(stack, stack[1:]))
    assert gap > 0
    for _, index, alpha, x in stack:
        tile.append(index)
        if Point.emits(alpha):
            active.append(index)
            color = .5+.03*x if x_color else (.9 if index < 41 else .2)
            contrib.append((alpha, color))
    # 由远及近复合两系数，等价于从近到远累乘
    black, through = 0, 1
    for alpha, color in reversed(contrib):
        black += alpha*(color-black)
        through *= 1-alpha
    assert through.real > .0001
    return black, through, (tuple(tile), tuple(active)), gap


def probe(s, j, aa, x_color, mode, p0):
    phase = (.17+j/48) % .5
    def raw(d):
        return scan(s, phase, d, aa, x_color)
    c0, t0, branch, gap = raw(0)
    norm = mode == 'norm'
    g = p0*(1-t0.real)/c0.real if norm else (p0-c0.real)/t0.real
    def evaluate(d):
        c, t, ids, _ = raw(d)
        value = g*c/(1-t) if norm else c+g*t
        return value.real, value.imag*1e20, [i == k for i, k in zip(branch, ids)]
    return evaluate, g, branch, gap, c0, t0
