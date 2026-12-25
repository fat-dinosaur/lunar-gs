"""纯合成行相机和泼溅局部导数的独立算例。只使用标准库，不读写文件。"""
from math import exp, sqrt, fsum
from sys import flags
from dataclasses import dataclass

HEIGHT = 30.0
H1, H2 = 0.37, 0.0
DX = 0.5
BG = 0.05
EPS = 1e-5


def hit(p, h, s, distance=HEIGHT):
    """行传感器的像素 p 所见水平交点。"""
    f = distance*(1+s*s)
    return -s*distance + (distance-h)*(s+p/f)/(1-s*p/f)


def physical(offset, s, stripe=False, exposure=True):
    """真实行内像素积分。曝光穿过九条等时扫描线。"""
    signals = []
    rows = range(-4, 5) if exposure else (0,)
    for j in rows:
        y = j/40
        a = y + 0.5
        b = a*a*(3-2*a)
        h = (H1+offset)*b
        radiance = 0.2+0.7*b
        # x=0 的材质边界在检测器上的位置。投影沿 x 单调。
        f = HEIGHT*(1+s*s)
        edge = f*s*h/(HEIGHT*(1+s*s)-h)
        cuts = [-0.5, min(0.5, max(-0.5, edge)), 0.5]
        for left, right in zip(cuts, cuts[1:]):
            x = hit((left+right)/2, h, s)
            increment = 0.1 if stripe and x > 0 else 0.0
            signals.append((right-left)*(radiance+increment))
    return fsum(signals)/len(rows)


@dataclass(frozen=True)
class Item:
    name: tuple
    lane: int
    key: float
    plane: float
    rgb: float
    alpha: float
    position: float
    shape: float
    kernel: str


def footprint(model, x, y, h, s, distance, sx, sy):
    """返回指数的负值、其对 h 的位置和形状导数、核分支、中心及交点深度。"""
    r = sqrt(1+s*s)
    co, si = 1/r, s/r
    f = distance*r*r
    X = co*x+si*h
    D = r*distance+si*x-co*h
    Z = r*(distance-h)
    assert D > 0.2 and Z > 0.2
    if model == "disk":
        # 水平面元射线交点。低通中心取截断椭圆投影包围盒的中心。
        t = x+s*h
        q = (t/sx)**2+(y/sy)**2
        extent = (3*sx)**2
        den = D*D-extent*si*si
        assert den > 0
        u = f*(X*D-extent*co*si)/den
        v = f*y*D/den
        low = 2*(u*u+v*v)
        if q <= low:
            return -0.5*q, -s*t/(sx*sx), 0., "ray", D, Z
        du = (f*(si*D-co*X)+2*co*D*u)/den
        dv = (-f*co*y+2*co*D*v)/den
        return -0.5*low, -2*(u*du+v*dv), 0., "low", D, Z

    assert model == "ellipsoid"
    # 透视微分作用于三个独立世界轴。保留核宽和倾斜的高度导数。
    u, v = f*X/D, f*y/D
    du, dv = (f*si+co*u)/D, co*v/D
    xx, xy, yy = 0.3, 0., 0.3
    xp = yp = cp = 0.
    for a, b, d, sd in ((co, 0., si, sx), (0., 1., 0., sy), (si, 0., -co, 0.15)):
        j = sd*(f*a-u*d)/D
        k = sd*(f*b-v*d)/D
        jp = (co*j-sd*du*d)/D
        kp = (co*k-sd*dv*d)/D
        xx += j*j
        xy += j*k
        yy += k*k
        xp += 2*j*jp
        cp += j*kp+k*jp
        yp += 2*k*kp
    det = xx*yy-xy*xy
    assert det > 0
    w, z = (yy*u-xy*v)/det, (xx*v-xy*u)/det
    pos = -(du*w+dv*z)
    shape = 0.5*(xp*w*w+2*cp*w*z+yp*z*z)
    return -0.5*(u*w+v*z), pos, shape, "ewa", D, Z


def build(offset, model, s=0.75, distance=HEIGHT, sx=1.15, sy=0.95,
          phase=0.17, same=False, common=False, gate=False):
    items = []
    for i, (y, h0, color) in enumerate(((0.5, H1, 0.9), (-0.5, H2, 0.2))):
        speed = 1. if i == 0 or common else 0.
        h = h0+speed*offset
        for j in range(-20, 21):
            x = j*DX+phase
            e, p, q, kind, D, Z = footprint(model, x, y, h, s, distance, sx, sy)
            a = 0.18*exp(e)
            assert a < 0.99
            if gate and a < 1/255:
                continue
            items.append(Item((i, j), i, D, Z, 0.9 if same else color, a,
                              speed*a*p, speed*a*q, kind))
    return items


def render(offset, model, order="center", **settings):
    items = build(offset, model, **settings)
    if order == "center":
        items.sort(key=lambda it: it.key)
    elif order == "plane":
        items.sort(key=lambda it: it.plane)
    elif order == "reverse":
        items.sort(key=lambda it: -it.key)
    else:
        raise ValueError(order)
    # 独立从后向前代入二元颜色与覆盖递推，并分别传递两条解析导数。
    value, cover = BG, 0.
    dc = ds = da = 0.
    for it in reversed(items):
        a = it.alpha
        diff = it.rgb-value
        dc = (1-a)*dc+it.position*diff
        ds = (1-a)*ds+it.shape*diff
        da = (1-a)*da+(it.position+it.shape)*(1-cover)
        value += a*diff
        cover += a*(1-cover)
    assert 1e-4 < 1-cover < 1
    normalized = BG+(value-BG)/cover
    dn = (dc+ds-(normalized-BG)*da)/cover
    signature = tuple((it.name, it.kernel) for it in items)
    return (value, cover, normalized), (dc+ds, da, dn), (dc, ds), signature


def checked(model, **kwargs):
    out, grad, parts, ids = render(0., model, **kwargs)
    worst = 0.
    for step in (EPS, EPS/4):
        plus = render(step, model, **kwargs)
        minus = render(-step, model, **kwargs)
        assert plus[3] == ids == minus[3]
        for a, b, ref in zip(plus[0], minus[0], grad):
            worst = max(worst, abs((a-b)/(2*step)-ref))
    assert worst < 1e-8
    return out, grad, parts, worst, ids


def difference(func):
    return (func(EPS)-func(-EPS))/(2*EPS)


def main():
    if flags.optimize:
        raise RuntimeError("本算例必须启用断言")
    s = 0.75
    zero = difference(lambda d: physical(d, s))
    positive = difference(lambda d: physical(d, s, True))
    assert abs(zero) < 1e-10 and positive < -0.01
    assert abs(difference(lambda d: physical(d, s, exposure=False))) < 1e-10
    assert abs(physical(0., s)-physical(0., s, exposure=False)) < 1e-12
    print("slit I, null, edge:", *(f"{v:.9f}" for v in (physical(0., s), zero, positive)))
    # 真实的竖直角宽在平坦面上改变足迹。沿行取中心，横行像素角坐标 v 均匀。
    f = HEIGHT*(1+s*s)
    def finite_pixel(h):
        d = sqrt(1+s*s)*(HEIGHT-h)
        return 0.4+0.3*(d/f)**2/12
    angular = difference(finite_pixel)
    theory = -0.6*(1+s*s)*HEIGHT/(12*f*f)
    assert abs(angular-theory) < 1e-10
    print("physical angular dI:", f"{angular:.9f}")
    cases = [
        ("disk", "disk", {}),
        ("disk-plane", "disk", dict(order="plane")),
        ("disk-reverse", "disk", dict(order="reverse")),
        ("disk-gate", "disk", dict(gate=True)),
        ("disk-plane-gate", "disk", dict(gate=True, order="plane")),
        ("disk-low", "disk", dict(sx=0.4, sy=0.35, gate=True)),
        ("disk-common", "disk", dict(common=True)),
        ("disk-nadir", "disk", dict(s=0.)),
        ("ell", "ellipsoid", {}),
        ("ell-plane", "ellipsoid", dict(order="plane")),
        ("ell-gate", "ellipsoid", dict(gate=True)),
        ("ell-common", "ellipsoid", dict(common=True)),
        ("ell-nadir", "ellipsoid", dict(s=0.)),
        ("ell-far", "ellipsoid", dict(distance=3000.)),
        ("ell-far-plane", "ellipsoid", dict(distance=3000., order="plane")),
        ("ell-gray", "ellipsoid", dict(same=True)),
    ]
    print("case count low C A dC dA dN dPosition dShape")
    results = {}
    errors = []
    for name, model, args in cases:
        val, grad, parts, err, ids = checked(model, **args)
        errors.append(err)
        results[name] = grad
        print(name, len(ids), sum(tag == "low" for _, tag in ids),
              *(f"{a:.9f}" for a in (*val[:2], *grad, *parts)))
    assert abs(results["disk"][0]) > 0.01 and abs(results["disk"][1]) < 1e-6
    assert abs(results["disk-plane"][0]) < 1e-6
    assert abs(results["disk-reverse"][0]+results["disk"][0]) < 1e-6
    assert abs(results["disk-nadir"][0]) < 1e-12
    assert abs(results["ell-gray"][2]) < 1e-12
    assert abs(results["ell-far-plane"][0]) < abs(results["ell-plane"][0])
    assert abs(results["disk-common"][0]) < 1e-6
    assert abs(results["ell-nadir"][0]) > 1e-4
    print("sweep model gate order min_dC max_dC max_abs_dA")
    for model in ("disk", "ellipsoid"):
        for gate in (False, True):
            for order in ("center", "plane"):
                response, coverage = [], []
                for i in range(16):
                    for slope in (-s, s):
                        shift = (i+0.35)*DX/16
                        _, grad, _, err, _ = checked(model, gate=gate, order=order,
                                                      s=slope, phase=shift)
                        errors.append(err)
                        response.append(grad[0])
                        coverage.append(abs(grad[1]))
                print(model, int(gate), order, *(f"{a:.9f}" for a in
                      (min(response), max(response), max(coverage))))
                if order == "center":
                    assert min(response) > 0.01
                if order == "plane" and model == "disk" and not gate:
                    assert max(map(abs, response)) < 1e-6
    print("cases, max_abs_error", len(errors), f"{max(errors):.3e}")
    # 基准正向最近的跨排深度事件。以身份对而非浮点相等判定换序。
    gap = s*DX-H1
    assert 0 < gap < 0.01
    print("offset_step, inversions, disk_secant, plane_secant")
    for step in (0.0001, 0.004, 0.006, 0.01):
        a, b = (render(sign*step, "disk") for sign in (1., -1.))
        ranks = {item: i for i, item in enumerate(a[3])}
        ids = [ranks[item] for item in b[3]]
        changed = sum(i > j for n, i in enumerate(ids) for j in ids[n+1:])
        v = (a[0][0]-b[0][0])/(2*step)
        pa, pb = (render(sign*step, "disk", order="plane")[0][0] for sign in (1., -1.))
        assert (changed > 0) == (step > gap)
        print(step, changed, f"{v:.9f}", f"{(pa-pb)/(2*step):.9f}")
    # 两个等 x、不同色的样本交换高度。对比两张真实不透明片的首交变化。
    def pair(d):
        weights = [0.18*exp(-((s*h/1.15)**2+(0.5/0.95)**2)/2) for h in (d, 0.)]
        a, b = weights
        if d < 0:
            return b*0.2+(1-b)*(a*0.9+(1-a)*BG)
        return a*0.9+(1-a)*(b*0.2+(1-b)*BG)
    jump = (0.18*exp(-0.5*(0.5/0.95)**2))**2*0.7
    assert abs(pair(EPS)-pair(-EPS)-jump) < 1e-9
    def opaque(front, back):
        return max(((front, 0.9), (back, 0.2)))[1]
    real = opaque(EPS, 0.)-opaque(-EPS, 0.)
    assert abs(real-0.7) < 1e-12
    print("swap prediction, measured, opaque:", f"{jump:.9f}", f"{pair(EPS)-pair(-EPS):.9f}",
          f"{real:.9f}")


if __name__ == "__main__":
    main()
