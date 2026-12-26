"""PT02 人工积分。只用标准库。q=0，数值变分在固定 x 计算。"""
import math
from fractions import Fraction as F


def rational_coefficients():
    """独立从原始张量按全导数缩并，避免从拟合提取首项。"""
    a = ((110, 20), (-30, 95))
    b = ((18, -12, 9), (8, 16, -14))
    h3 = ((14, -7, 4, 9), (-11, 5, 12, -6))
    j = ((13, -8), (4, 17))
    m = ((-9, 11, 5), (15, -6, 13))
    v = F(37, 100), F(-23, 100)
    g = F(7, 10), F(-9, 10)
    h = ((F(6, 5), F(-2, 5)), (F(-2, 5), F(3, 5)))
    ids = range(2)

    # A, B, C, J, M 全部同时乘 100，解线性方程时相消。
    def solve(z):
        det = a[0][0]*a[1][1]-a[0][1]*a[1][0]
        return (F(a[1][1]*z[0]-a[0][1]*z[1], det),
                F(a[0][0]*z[1]-a[1][0]*z[0], det))

    def along(tensor, i, k):
        return sum(tensor[i][k+p]*v[p] for p in ids)

    H, dH = [], []
    for k in range(3):
        w = solve([b[i][k] for i in ids])
        dw = solve([m[i][k]+along(h3, i, k) -
                    sum((j[i][n]+along(b, i, n))*w[n] for n in ids) for i in ids])
        H.append(w)
        dH.append(dw)

    def drift(z):
        return [sum(z[2*i][n]/2+z[i+n][i] for i in ids) for n in ids]

    d, dd = drift(H), drift(dH)
    value = sum(g[i]*d[i] for i in ids)
    change = sum(g[i]*dd[i]+d[i]*sum(h[i][k]*v[k] for k in ids) for i in ids)
    return value, change


def polynomial(x, y, t):
    """返回 P，DP 的两行，两个对称 Hessian 各自的 xx,xy,yy。"""
    xx, xy, yy = x*x, x*y, y*y
    p = 1.1*x+.2*y+(.18*xx-.24*xy+.09*yy)/2
    p += (.14*x*xx-.21*xx*y+.12*x*yy+.09*y*yy)/6
    p += t*(-.361+.13*x-.08*y+(-.09*xx+.22*xy+.05*yy)/2)
    q = -.3*x+.95*y+(.08*xx+.32*xy-.14*yy)/2
    q += (-.11*x*xx+.15*xx*y+.36*x*yy-.06*y*yy)/6
    q += t*(.3295+.04*x+.17*y+(.15*xx-.12*xy+.13*yy)/2)
    px = 1.1+.18*x-.12*y+(.14*xx-.14*xy+.04*yy)/2+t*(.13-.09*x+.11*y)
    py = .2-.12*x+.09*y+(-.07*xx+.08*xy+.09*yy)/2+t*(-.08+.11*x+.05*y)
    qx = -.3+.08*x+.16*y+(-.11*xx+.10*xy+.12*yy)/2+t*(.04+.15*x-.06*y)
    qy = .95+.16*x-.14*y+(.05*xx+.24*xy-.06*yy)/2+t*(.17-.06*x+.13*y)
    hp = .18+.14*x-.07*y-.09*t, -.12-.07*x+.04*y+.11*t, .09+.04*x+.09*y+.05*t
    hq = .08-.11*x+.05*y+.15*t, .16+.05*x+.12*y-.06*t, -.14+.12*x-.06*y+.13*t
    return p, q, px, py, qx, qy, hp, hq


def geometry(name, x, y, t):
    if name == "general":
        return polynomial(x, y, t)
    if name == "mixed":
        u, b = x-t, .6+.4*t
        return u, (1+b*u)*y, 1, 0, b*y, 1+b*u, (0, 0, 0), (0, b, 0)
    if name == "shear":
        k = .6+t
        return x+k*y*y/2, y, 1, k*y, 0, 1, (0, 0, k), (0, 0, 0)
    raise ValueError(name)


def residuals(model, sigma):
    """复步长使用双线性延拓，不对复数取共轭。"""
    p, q, a, b, c, d, h, k = model
    det = a*d-b*c
    if abs(det) < .05:
        raise ArithmeticError("计算片内投影退化")
    u, v = (d*p-b*q)/det, (a*q-c*p)/det
    l, m, n = ((d*r-b*s)/det for r, s in zip(h, k))
    i, j, z = ((a*s-c*r)/det for r, s in zip(h, k))
    shift = (u+sigma**2*(1.5*l+.5*n+j), v+sigma**2*(.5*i+1.5*z+m))
    damping = 2*(1+(l*l+2*m*m+n*n+i*i+2*j*j+z*z)*(u*u+v*v))
    bent = (u+(l*u*u+2*m*u*v+n*v*v)/damping, v+(i*u*u+2*j*u*v+z*v*v)/damping)
    return (u, v), shift, bent


STEP = 1e-20
NAMES = ("raw", "A", "B")


def kernel(u, v, sigma):
    # u,v 已在 t=i*STEP 处取值。虚部除以步长约为固定材料点的 t 导数。
    r2 = u*u+v*v
    return math.exp(-r2.real/(2*sigma*sigma)), -r2.imag/(2*sigma*sigma*STEP)


def expectation(samples):
    w, c, score = zip(*samples)
    denom = math.fsum(w)
    avg = math.fsum(a*b for a, b in zip(w, c))/denom
    jac = math.fsum(a*(b-avg)*d for a, b, d in samples)/denom
    return avg, jac


def material(name, x, y):
    if name == "general":
        return .7*x-.9*y+.6*x*x-.4*x*y+.3*y*y+.2*x*x*y-.15*y**3
    if name == "mixed":
        return x+.75*x*x
    return x


def target(name, sigma):
    if name == "general":
        return .9*sigma**2, .466+.0575*sigma**2
    if name == "mixed":
        return .75*sigma**2, 1.
    return (sigma**2 if name == "square" else 0.), 0.


def integrated(name, sigma, width, step):
    """缩放到 z 网格做中点积分，权重导数不移动求积点。"""
    samples = [[] for _ in NAMES]
    second = [[] for _ in NAMES] if name == "shear" else None
    n = round(width/step)
    xs = [(i+.5)*step*sigma for i in range(-n, n)]
    for x in xs:
        for y in xs:
            c = material(name, x, y)
            model = geometry(name, x, y, 1j*STEP)
            for k, (u, v) in enumerate(residuals(model, sigma)):
                w, score = kernel(u, v, sigma)
                samples[k].append((w, c, score))
                if second is not None:
                    second[k].append((w, x*x, score))
    out = {name: list(map(expectation, samples))}
    if second is not None:
        out["square"] = list(map(expectation, second))
    return out


def theory(name, rule):
    """返回检查幂次和已另行推导的系数。空系数只检验阶数。"""
    if rule == "raw":
        if name == "general":
            return 2, tuple(map(float, rational_coefficients()))
        if name == "mixed":
            return 2, (.6, 1.3)
        if name == "shear":
            return 2, (.3, .5)
        return 4, (.27, .9)
    if name == "square" and rule == "A":
        return 4, (.18, .6)
    if name == "shear" and rule == "B":
        return 4, (.648, 3.24)
    if name == "shear" and rule == "A":
        return 0, (0., 0.)
    if name == "square" and rule == "B":
        # 偶材料使该剪切例四阶项也消失，记录四阶缩放量，不强制拟合。
        return 4, (0., 0.)
    return 4, (None, None)


def smooth():
    previous = {}
    for level in (16, 32, 64, 128):
        sigma = 1/level
        for name in ("general", "mixed", "shear"):
            coarse = integrated(name, sigma, 10, .25)
            fine = integrated(name, sigma, 12, .125)
            for field, values in fine.items():
                for k, rule in enumerate(NAMES):
                    order, coeff = theory(field, rule)
                    for d, kind in enumerate(("value", "variation")):
                        val = values[k][d]
                        change = abs(val-coarse[field][k][d])
                        err = val-target(field, sigma)[d]
                        key = field, rule, kind
                        before = previous.get(key)
                        slope = None
                        if before and abs(err) > max(5e-14, 10*change):
                            slope = math.log2(abs(before/err))
                        previous[key] = err
                        yield dict(field=field, rule=rule, kind=kind, sigma=sigma, error=err,
                                   order_scale=order, scaled=err/sigma**order, prediction=coeff[d],
                                   observed_order=slope, refinement_gap=change)
