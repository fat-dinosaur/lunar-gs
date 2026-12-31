"""单核双目，精确有理输入的厚度与谱盒交集。只依赖标准库。"""
from fractions import Fraction as F
from itertools import combinations
from typing import NamedTuple


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def cross(x, y):
    return tuple(x[i-2]*y[i-1]-x[i-1]*y[i-2] for i in range(3))


def inverse_columns(A):
    adj = tuple(cross(A[i-2], A[i-1]) for i in range(3))
    det = F(dot(A[0], adj[0]))
    if not det:
        raise ValueError("退化双目")
    return tuple(tuple(x/det for x in col) for col in adj)


class Band(NamedTuple):
    # |h-mid| ≤ sqrt(rad2)，strict 为真时改用严格小于。
    mid: F
    rad2: F
    strict: bool = False

    def contains(self, h):
        d = (h-self.mid)**2
        return d < self.rad2 or (d == self.rad2 and not self.strict)

    def meets(self, other):
        # 两中心距离与半径和比较，根号移项后仅在非负侧平方。
        t = (self.mid-other.mid)**2-self.rad2-other.rad2
        s = t*t-4*self.rad2*other.rad2
        return t < 0 or s < 0 or (s == 0 and not (self.strict or other.strict))


def domain(A, obs, lower=0, upper=None, projected=()):
    """A 的行顺序 l,r,v。obs 为 a,b,c,d,e。仅传整数或 Fraction。
    lower、upper 是物方谱方差界。projected 为若干 (单位法向, 方差下界, 方差上界)。
    返回各 Band 的交集，空元组表示不可行。每个候选 h 须满足所有 Band。
    """
    G = inverse_columns(A)
    a, b, c, d, e = map(F, obs)
    if c <= 0 or a*c <= d*d or b*c <= e*e:
        return ()
    bands = [Band(d*e/c, (a-d*d/c)*(b-e*e/c), True)]
    i, j, k = A
    gram = dot(i, i), dot(j, j), dot(k, k), dot(i, k), dot(j, k), dot(i, j)
    for sign, scale in ((1, lower), (-1, upper)):
        if scale is None:
            continue
        x, y, z, p, q, m = (sign*(v-F(scale)*w)
                            for v, w in zip((a, b, c, d, e, 0), gram, strict=True))
        if z < 0 or (z == 0 and (p or q)):
            return ()
        if z:
            x, y, m = x-p*p/z, y-q*q/z, m-p*q/z
        if x < 0 or y < 0:
            return ()
        bands.append(Band(-sign*m, x*y))
    for n, lo, hi in projected:
        if dot(n, n) != 1:
            raise ValueError("法向须为单位向量")
        if lo > hi:
            return ()
        u, v, w = (dot(n, g) for g in G)
        base = a*u*u+b*v*v+c*w*w+2*w*(d*u+e*v)
        slope = 2*u*v
        if slope:
            bands.append(Band((F(lo)+hi-2*base)/(2*slope), ((F(hi)-lo)/(2*slope))**2))
        elif not lo <= base <= hi:
            return ()
    # 有限个一维区间两两相交当且仅当共交。
    return tuple(bands) if all(x.meets(y) for x, y in combinations(bands, 2)) else ()


def accepts(bands, h):
    return bool(bands) and all(b.contains(h) for b in bands)


def check():
    """从物方直接投影，另用全部主子式逐点检查谱界。"""
    mm2 = F(1, 10**6)
    A = ((100, 0, -10), (100, 0, 10), (0, 100, 0))
    obs = (1, 1, 1, 0, 0)
    z = (0, 0, 1)
    y = (0, 1, 0)
    box = domain(A, obs, mm2, 100*mm2)
    joint = domain(A, obs, mm2, 100*mm2, [(z, mm2, 4*mm2)])
    assert accepts(box, F(49, 50)) and not accepts(box, F(97, 100))
    assert accepts(joint, F(1249, 1250)) and accepts(joint, F(4999, 5000))
    assert not accepts(joint, F(999, 1000)) and not accepts(joint, F(9999, 10000))
    assert domain(A, obs, projected=[(y, 100*mm2, 100*mm2)])
    assert not domain(A, obs, projected=[(y, 0, 99*mm2)])
    assert not domain(A, obs, projected=[(z, 0, 0)])  # 仅能触及正定域外的端点
    assert not domain(A, (1, 1, 1, F(1, 10), 0), upper=100*mm2)
    assert not domain(A, obs, lower=101*mm2)
    for k, h, vals in [(10, F(-49, 50), (1, 100, 9900)),
                       (10, F(4999, 5000), (F(9999, 100), 100, 1)),
                       (100, F(-49, 50), (1, 100, 99)),
                       (100, F(49, 50), (99, 100, 1))]:
        x, v, w = vals
        assert min(vals) == 1
        assert ((10000*x+k*k*w)*mm2, 10000*v*mm2) == (1, 1)
        assert (10000*x-k*k*w)*mm2 == h
    for h in (F(-3, 5), F(3, 5)):
        x, w = 50*(1+h), 5000*(1-h)
        assert 101/(1/x+100/w) == 2525*(1-h*h) == 1616

    def congruence(B, T):
        return tuple(tuple(dot(r, [dot(row, s) for row in T]) for s in B) for r in B)

    def minors(T, t, sign, strict=False):
        a, b, c = (sign*(T[i][i]-t) for i in range(3))
        d, e, h = (sign*x for x in (T[0][2], T[1][2], T[0][1]))
        m = min(a, b, c, a*b-h*h, a*c-d*d, b*c-e*e,
                a*b*c+2*d*e*h-a*e*e-b*d*d-c*h*h)
        return m > 0 if strict else m >= 0

    A = ((100, 0, -75), (100, 0, 25), (0, 100, -25))
    G = ((1, 3, 0), (-1, 1, 4), (-4, 4, 0))  # 手算逆矩阵的 400 倍
    a, b, c, d, e = obs = (2, 3, 1, F(1, 2), F(-1, 3))
    n = (F(3, 5), 0, F(4, 5))
    R = ((F(3, 5), F(-4, 5), 0), (F(4, 5), F(3, 5), 0), z)
    rotated = lambda v: tuple(dot(row, v) for row in R)
    count = ok = 0
    for lo, hi in ((0, 300), (10, 900), (40, 900)):
        bounds = domain(A, obs, lo*mm2, hi*mm2, [(n, 100*mm2, 500*mm2)])
        assert bounds == domain(tuple(map(rotated, A)), obs, lo*mm2, hi*mm2,
                                [(rotated(n), 100*mm2, 500*mm2)])
        for i in range(-48, 49):
            h = F(i, 16)
            C = ((a, h, d), (h, b, e), (d, e, c))
            S = tuple(tuple(F(x, 400**2) for x in row) for row in congruence(G, C))
            assert congruence(A, S) == C
            ref = (minors(S, 0, 1, True) and minors(S, lo*mm2, 1)
                   and minors(S, hi*mm2, -1)
                   and 100*mm2 <= congruence((n,), S)[0][0] <= 500*mm2)
            assert accepts(bounds, h) == ref
            count += 1
            ok += ref
    assert 0 < ok < count
    print(f"PASS  h in [1249/1250,4999/5000]  direct_checks={count}  accepted={ok}")


if __name__ == "__main__":
    check()
