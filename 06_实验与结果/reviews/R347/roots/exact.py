"""单坐标 Adam 反解的有理输入裁判。所有分支的判号用有理数。"""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as Q


def _sign(a):
    return (a > 0) - (a < 0)


def _signed_root(a, b, d):
    """a + b sqrt(d) 的符号。"""
    if not d or not b:
        return _sign(a)
    if a * b >= 0:
        return _sign(b)
    return _sign(a) * _sign(a * a - b * b * d)


@dataclass(frozen=True)
class Root:
    """a + b sqrt(d)，允许不同表示有相同值。比较用 cmp。"""
    a: Q
    b: Q = Q(0)
    d: Q = Q(0)

    def scaled(self, k):
        return Root(self.a * k, self.b * k, self.d)

    def cmp(self, other):
        """比较 a+b√d 与 c+f√h。先比两侧符号，同号再平方。"""
        if not isinstance(other, Root):
            other = Root(Q(other))
        a, b, d = self.a - other.a, self.b, self.d
        u = _signed_root(a, b, d)
        v = _sign(other.b) if other.d else 0
        if u != v:
            return _sign(u - v)
        return u * _signed_root(a*a + b*b*d - other.b**2 * other.d, 2*a*b, d)

    def decimal(self, prec=50):
        """仅作展示。异号相加时乘共轭。"""
        with localcontext() as ctx:
            ctx.prec = prec

            def number(q):
                return Decimal(q.numerator) / Decimal(q.denominator)

            r = number(self.b) * number(self.d).sqrt()
            if self.a * self.b < 0:
                return number(self.a**2 - self.b**2 * self.d) / (number(self.a) - r)
            return number(self.a) + r


def _ratio(n, z, d):
    """n/(z+√d)，z≥0，d≥0，分母正。"""
    h = z*z - d
    return Root(n*z/h, -n/h, d) if h else Root(n/(2*z))


@dataclass(frozen=True)
class Answer:
    # roots 和 ray 给出原目标的全部有限解。ray 的 None 表示无穷端。
    roots: tuple
    ray: tuple | None
    # 达到最近步长的代表梯度。None 表示下确界不可达。
    chosen: Root | None
    # 已含学习率的有符号参数步长。不可达时只给极限。
    step: Root


def inverse(p, w, c, e, target, clip=None, scale=1):
    """求 scale*(g+p)/(sqrt(c*(g²+w))+e) = target，clip 可给有限闭区间。"""
    p, w, c, e, target, scale = map(Q, (p, w, c, e, target, scale))
    if w < 0 or min(c, e, scale) <= 0:
        raise ValueError("要求 w≥0 且 c,e,scale>0")
    sign = -1 if p < 0 else 1
    p, y = abs(p), sign * target / scale
    bounds = None
    if clip is not None:
        lo, hi = map(Q, clip)
        if lo > hi:
            raise ValueError("截断区间为空")
        bounds = (lo, hi) if sign > 0 else (-hi, -lo)

    def allowed(x):
        return bounds is None or (x.cmp(bounds[0]) >= 0 and x.cmp(bounds[1]) <= 0)

    def solve_ray():
        lo, hi = (Q(0), None) if bounds is None else (max(Q(0), bounds[0]), bounds[1])
        if hi is not None and hi < lo:
            return None
        if sign > 0:
            return (lo, hi)
        return (None if hi is None else -hi, -lo)

    a, k = p - e*y, 1 - c*y*y
    disc = a*a + k*w
    candidates = []
    if not y:
        candidates = [Root(-p)]
    elif k:
        if disc >= 0:
            for direction in ((1, -1) if disc else (1,)):
                x = Root(-a/k, Q(direction)/k, c*y*y*disc)
                if x.cmp(-a) * y >= 0:
                    candidates.append(x)
    elif a:
        x = Root((w - a*a)/(2*a))
        if x.cmp(-a) * y >= 0:
            candidates = [x]
    elif not w:
        # 此处 p≥0 强制 y>0，未平方等式为 x=|x|。
        ray = solve_ray()
        if ray is not None:
            return Answer((), ray, Root(ray[0 if sign > 0 else 1]), Root(target))

    roots = tuple(x.scaled(sign) for x in candidates if allowed(x))
    if roots:
        chosen = roots[0]
        for x in roots[1:]:
            if x.scaled(x.cmp(0)).cmp(chosen.scaled(chosen.cmp(0))) < 0:
                chosen = x
        return Answer(roots, None, chosen, Root(target))

    # 原目标无解。仅闭区间端点和实际峰值可以最优。
    choices = []
    if bounds is not None:
        for x in bounds:
            choices.append((Root(x), _ratio(x+p, e, c*(x*x+w))))
    h = c*p*p - e*e
    if h > 0:
        d = w*(h+c*w)
        x = Root(c*p*w/h, e/h, d)
        if allowed(x) and (bounds is not None or y > 0):
            choices.append((x, _ratio(p*p+w, p*e, d)))
    if not choices:
        return Answer((), None, None, Root(0, sign * _sign(y) * scale, 1/c))
    best, val = choices[0]
    for point, value in choices[1:]:
        if val.cmp(y) * value.cmp(val) < 0:
            best, val = point, value
    return Answer((), None, best.scaled(sign), val.scaled(scale * sign))


def adam(m, v, t, b1, b2, eps, lr, target, clip=None):
    """m,v 为更新前，t 为本次计数，target 为旧参数减新参数。"""
    m, v, b1, b2, eps, lr = map(Q, (m, v, b1, b2, eps, lr))
    if not (type(t) is int and t > 0 and 0 <= b1 < 1 and 0 <= b2 < 1 and v >= 0):
        raise ValueError("Adam 历史或系数无效")
    return inverse(b1*m/(1-b1), b2*v/(1-b2), (1-b2)/(1-b2**t), eps,
                   target, clip, lr*(1-b1)/(1-b1**t))
