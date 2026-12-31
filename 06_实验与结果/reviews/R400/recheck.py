"""单候选独立数值复核。只读内存；脚本直接运行时只检查手造例。

JSON 数值按实际传入的二进制浮点数或整数解释。针孔几何用有理数，
指数用 86 位 Decimal，后续用向外取整的整数上下界。证据落在数值
不确定带内时拒收，请勿据此反推相反结论。本程序不是形式证明。
"""

from decimal import Context, Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from math import isfinite

_UNIT = 1 << 224


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _num(x):
    _need(type(x) is int or (type(x) is float and isfinite(x)), "需要有限数值")
    return x


def _vec(xs, n):
    _need(len(xs) == n, "向量长度错误")
    return tuple(map(_num, xs))


def _pair(xs):
    lo, hi = _vec(xs, 2)
    _need(lo <= hi, "空区间")
    return lo, hi


def _exp_bounds(t):
    """exp(-t)，用 _UNIT 为分母返回分子上下界，t 是非负有理数。"""
    _need(t >= 0, "负二次型")
    if not t:
        return _UNIT, _UNIT
    if t >= 200:
        return 0, 1  # exp(-200) < 2^-224，保留非零尾部的可能性
    with localcontext(Context(prec=86)):
        # [0,200] 内参数舍入误差 < 1e-82，exp 在负半轴 1-Lipschitz。
        # Decimal.exp 正确舍入。两者之和远小于 2^-224。
        e = (-Decimal(t.numerator) / Decimal(t.denominator)).exp()
        n, d = e.as_integer_ratio()
    a = (n * _UNIT) // d
    return max(0, a - 1), min(_UNIT, a + 2)


@lru_cache(maxsize=512)
def _responses(cam, pixels, xyz, scale, quat):
    """同一几何核的全部响应，缓存键只含不可变几何量。"""
    f, baseline, blur = map(F, cam)
    x, y, z = map(F, xyz)
    w, i, j, k = map(F, quat)
    _need(z > 0 and min(scale) > 0, "需要正深度与正半轴")
    norm2 = w*w + i*i + j*j + k*k
    _need(norm2 > 0, "零四元数")
    # 未归一化四元数的旋转矩阵各列，除以模长平方等价于先归一化。
    rot = ((norm2-2*(j*j+k*k), 2*(i*j+w*k), 2*(i*k-w*j)),
           (2*(i*j-w*k), norm2-2*(i*i+k*k), 2*(j*k+w*i)),
           (2*(i*k+w*j), 2*(j*k-w*i), norm2-2*(i*i+j*j)))
    axes = [tuple(F(s)*a/norm2 for a in col) for s, col in zip(scale, rot)]
    ellipses = {}
    for eye in {p[0] for p in pixels}:
        cx, cy = (x-eye*baseline)/z, y/z
        # 对三根已缩放的半轴分别作用投影微分，再叠加外积。
        dx = [f*(a-cx*c)/z for a, _, c in axes]
        dy = [f*(b-cy*c)/z for _, b, c in axes]
        xx = blur + sum(v*v for v in dx)
        yy = blur + sum(v*v for v in dy)
        xy = sum(a*b for a, b in zip(dx, dy))
        det = xx*yy - xy*xy
        _need(det > 0, "屏幕协方差奇异")
        ellipses[eye] = f*cx, f*cy, yy/(2*det), -xy/det, xx/(2*det)
    out = []
    for eye, u, v in pixels:
        cu, cv, a, b, c = ellipses[eye]
        du, dv = F(u)-cu, F(v)-cv
        out.append(_exp_bounds((a*du + b*dv)*du + c*dv*dv))
    return tuple(out)


def verify(case, index, bounds, separate, result):
    """验证通过（含 unknown 无声明）返回 None；缺字段或不通过则抛异常。"""
    status = result["status"]
    _need(status in ("feasible", "excluded", "unknown"), "未识别状态")
    old = list(case["old"])
    _need(type(index) is int and -1 <= index < len(case["options"]), "候选编号错误")
    _need(type(separate) is bool, "双眼开关错误")
    layers = old + ([] if index < 0 else [case["options"][index]])
    n = len(layers)
    _need(len(bounds) == n * (2 if separate else 1), "灰度盒维数错误")
    box = list(map(_pair, bounds))
    if status == "unknown":
        return
    cam = _vec(case["cam"], 3)
    _need(cam[0] > 0 and cam[2] >= 0, "相机参数错误")
    pixels = tuple(_vec(p, 3) for p in case["pixels"])
    _need(pixels and all(p[0] in (0, 1) for p in pixels), "眼别或像素数错误")
    eyes = [int(p[0]) * n if separate else 0 for p in pixels]
    image = _vec(case["image"], len(pixels))
    bg, eps = _num(case["bg"]), _num(case["eps"])
    _need(eps > 0, "容差必须为正")
    amin, amax = (0, 0) if index < 0 else _pair(case["interval"])
    alphas = [_num(layer["alpha"]) for layer in old]
    _need(all(0 <= a <= 1 for a in [amin, amax, *alphas]), "不透明度越界")

    values = [bg, eps, *image, *alphas, *(x for pair in box for x in pair)]
    if status == "feasible":
        a = _num(result["a"])
        colors = _vec(result["x"], len(box))
        _need(amin <= a <= amax, "新增不透明度越界")
        _need(all(l <= c <= h for c, (l, h) in zip(colors, box)), "灰度越界")
        values.extend((a, *colors))
    else:
        cover = []
        for lo, hi, lam in result["cover"]:
            _need(amin <= _num(lo) <= _num(hi) <= amax, "覆盖段越界")
            _need(len(lam) == len(pixels) and all(type(v) is int for v in lam)
                  and any(lam), "分离向量必须为非零整向量")
            cover.append((lo, hi, tuple(lam)))
            values.extend((lo, hi))
        _need(cover, "没有覆盖段")
        edge = amin
        for lo, hi, _ in sorted(cover):
            _need(lo <= edge, "覆盖有缺口")
            edge = max(edge, hi)
        _need(edge == amax, "覆盖未到右端点")

    # 任意有限 binary64 和整数的分母都是二次幂，所有输入可无损通分。
    unit = max(_UNIT, max(x.as_integer_ratio()[1] for x in values))

    def fixed(x):
        p, q = x.as_integer_ratio()
        return p * (unit // q)

    target = tuple(map(fixed, image))
    tol, back = fixed(eps), fixed(bg)
    limits = [(fixed(l), fixed(h)) for l, h in box]
    response = [_responses(cam, pixels, _vec(layer["xyz"], 3),
                           _vec(layer["scale"], 3), _vec(layer["quat"], 4))
                for layer in layers]
    order = sorted(range(n), key=lambda j: layers[j]["xyz"][2])

    def opacity(j, alpha):
        v = fixed(alpha)
        return tuple((v*l // _UNIT, -(-v*h // _UNIT)) for l, h in response[j])

    fixed_layers = [opacity(j, alpha) for j, alpha in enumerate(alphas)]

    def stack(alpha):
        return fixed_layers if index < 0 else fixed_layers + [opacity(n-1, alpha)]

    if status == "feasible":
        gray = tuple(map(fixed, colors))
        weights = stack(a)
        for p, offset in enumerate(eyes):
            low = high = back
            for j in reversed(order):
                l, h = weights[j][p]
                c = gray[offset+j]
                # 对背景单调，对遮盖率的单调方向取决于前后灰度差。
                low += (c-low) * (l if c >= low else h) // unit
                high -= (high-c) * (h if c >= high else l) // unit
            _need(target[p]-tol <= low and high <= target[p]+tol,
                  f"像素 {p} 未通过可行回代")
        return

    def support(alpha, lam):
        # 列系数先按同一灰度变量跨像素求和，再在盒内最大化。
        # 对有符号的 lambda 保留两端，背景是已知常数列。
        weights = stack(alpha)
        lower, upper = [0]*len(box), [0]*len(box)
        total = 0
        for p, v in enumerate(lam):
            if not v:
                continue
            t0 = t1 = unit
            for j in order:
                l, h = weights[j][p]
                w0, w1 = t0*l // unit, -(-t1*h // unit)
                lower[eyes[p]+j] += v * (w0 if v > 0 else w1)
                upper[eyes[p]+j] += v * (w1 if v > 0 else w0)
                t0, t1 = t0*(unit-h) // unit, -(-t1*(unit-l) // unit)
            total += max(v*t0*back, v*t1*back)
        for l, h, (u, v) in zip(lower, upper, limits):
            total += max(l*u, l*v, h*u, h*v)
        return total

    # 固定灰度时仅一次出现新增核，预测对 a 仿射。每段两端用同一分离向量。
    for k, (lo, hi, lam) in enumerate(cover):
        left = sum(v*y - abs(v)*tol for v, y in zip(lam, target)) * unit
        for a in (lo,) if lo == hi else (lo, hi):
            _need(left > support(a, lam), f"覆盖段 {k} 在 {a!r} 未通过严格分离")


def _selftest():
    """只使用手造数据和可直接展开的投影。"""
    from math import exp, nextafter

    kernel = dict(xyz=[0, 0, 1], scale=[2, 1, 1], quat=[1, 0, 0, 0])
    case = dict(id="toy", cam=[2, .5, 1], pixels=[[0, 0, 0], [1, -1, 0]],
                bg=.125, old=[dict(kernel, alpha=.5, gray=.25)], options=[kernel],
                interval=[0, 1], image=[.34375, .46875], eps=.001)
    box = [[0, 1]] * 2

    def feasible(a, *x):
        return dict(status="feasible", a=a, x=x)

    def excluded(*cover):
        return dict(status="excluded", cover=cover)

    def reject(*args):
        try:
            verify(*args)
        except ValueError:
            return
        raise AssertionError("错误证据未拒绝")

    # 同深度旧核在前。分眼可行，但共享颜色的两像素必同值。
    verify(case, 0, box*2, True, feasible(.5, .25, .75, .75, .25))
    reject(case, 0, box*2, True, feasible(.5, .25, .75, .25, .75))
    sep = excluded([.5, 1, [-2, 2]], [0, .5, [-1, 1]])
    verify(case, 0, box, False, sep)
    reject(case, 0, box*2, True, sep)
    reject(case, 0, box, False, excluded([0, .5, [-1, 1]],
                                         [nextafter(.5, 1), 1, [-1, 1]]))
    reject(case, 0, box, False, excluded([0, 1, [-1., 1]]))
    reject(case, 0, box, False, excluded([0, 1, [1, -1]]))
    reject(case, 0, box, False, excluded([0, 1, [0, 0]]))
    reject(case, 0, box, False, feasible(float("nan"), 0, 0))
    reject(case, 0, box, False, feasible(.5, .25, 1.1))

    # 无新增、恰触容差边界，以及仅在一个端点分离的错误证据。
    point = [[.25, .25]]
    edge = dict(case, image=[.3125]*2, eps=.125)
    verify(edge, -1, point, False, feasible(0, .25))
    reject(edge, -1, point, False, feasible(.1, .25))
    reject(edge, -1, point, False, excluded([0, 0, [1, 0]]))
    reject(edge, -1, point, False, excluded())
    beyond = dict(edge, image=[nextafter(.3125, 1)]*2)
    verify(beyond, -1, point, False, excluded([0, 0, [1, 0]]))
    reject(beyond, -1, point, False, feasible(0, .25))
    reject(beyond, 0, point+[[.75, .75]], False, excluded([0, 1, [1, 0]]))
    verify(dict(case, old=[], image=[0, 0]), -1, [], False, excluded([0, 0, [-1, 0]]))
    verify(case, 0, box, False, dict(status="unknown"))

    # 绕 y 轴旋转后，两眼在相同中心偏移处的横向方差不同。
    tilted = dict(kernel, quat=[2, 0, 1, 0], alpha=1, gray=1)
    probe = dict(case, old=[tilted], pixels=[[0, 1, 2], [1, 0, 2]], bg=0,
                 image=[exp(-.5*(1/v+4/5)) for v in (9.32, 6.48)], eps=1e-14)
    verify(probe, -1, [[1, 1]], False, feasible(0, 1))
    reject(dict(probe, image=probe["image"][::-1]), -1, [[1, 1]], False, feasible(0, 1))
    # 绕 z 轴旋转，非零 xy 协方差；半径很远的尾不能直接截断。
    oblique = dict(tilted, quat=[2, 0, 0, 1])
    q = [(12.68 - 4*5.76 + 4*v) / (v*12.68 - 5.76**2) for v in (9.32, 10.32)]
    verify(dict(probe, old=[oblique], image=[exp(-v/2) for v in q]),
           -1, [[1, 1]], False, feasible(0, 1))
    tail = dict(probe, pixels=[[0, 0, 20]], image=[exp(-40)], eps=1e-30)
    verify(tail, -1, [[1, 1]], False, feasible(0, 1))
    reject(dict(tail, image=[0]), -1, [[1, 1]], False, feasible(0, 1))


if __name__ == "__main__":
    _selftest()
    print("recheck self-test passed")
