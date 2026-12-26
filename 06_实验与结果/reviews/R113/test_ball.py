"""R113 二维确定性复算。复数只表示二维向量，不取样，不读数据。"""
import math
import unittest


def dot(z, w):
    return (z.conjugate() * w).real


def observed(u, p, a):
    """直接投影前后预测，再作两次相减。"""
    A = abs(u)
    if A == 0:
        return 0., 0.
    b, c = dot(u, p) / A, dot(u, p + a) / A
    return c - b, (b - A)**2 - (c - A)**2


def theory(v, r, p, a):
    """文中上下界及严格改善时的保证量；None 表示拒判。"""
    V = abs(v)
    if V <= r:
        return -abs(a), abs(a), None
    e, h = v / V, r / V
    k = math.sqrt(1 - h*h)

    def upper(d):
        l = dot(d, e)
        return abs(d) if l >= k * abs(d) else k*l + h*abs(d - l*e)

    c = (p + a/2) / 2
    s, ds = dot(v, a), r * abs(a)
    tmin = max(0., abs(v-c) - r)**2 - abs(c)**2
    tmax = (abs(v-c) + r)**2 - abs(c)**2
    bound = None
    if s - ds > 0 and tmin > 0:
        bound = 2*(s - ds)*tmin/(V + r)**2
    if s + ds < 0 and tmax < 0:
        bound = 2*(s + ds)*tmax/(V + r)**2
    return -upper(-a), upper(a), bound


def rim_stationary(v, r, a):
    """绕圆周直接求 ΔB 极值。球外原点时各可行射线均与圆周相交。
    u=v+r*n，单位法向 n。求导得零需要 u 平行 a 或 u 垂直 n。
    前者给内积 n·(ia)=-v·(ia)/r，后者 n·v=-r。
    """
    if r == 0 or a == 0:
        return [v]
    points = []
    for w, rhs in ((1j*a, -dot(v, 1j*a)/r), (v, -r)):
        if abs(rhs) <= abs(w):
            axis = w / abs(w)
            arc = math.acos(rhs / abs(w))
            for side in (-1, 1):
                points.append(v + r*axis*(math.cos(arc) + side*1j*math.sin(arc)))
    return points


def strict_by_roots(v, r, p, a):
    """不求边缘界。直接检验圆周上两因子有没有零点。
    若球不含原点，穿过球内的零集必穿圆周，因为直线和圆都经原点。
    圆周因子形如 c+d cosθ+e sinθ。半角正切代换后检查二次式实根。
    """
    if abs(v) <= r or observed(v, p, a)[1] <= 0:
        return False
    for f in (lambda u: dot(u, a), lambda u: dot(u, u-p-a/2)):
        b0, b2 = f(v + r), f(v - r)
        b1 = 2*f(v + 1j*r) - b0 - b2
        if b2 == 0 or b1*b1 >= 4*b0*b2:  # θ=π 单列，含相切
            return False
    return True


class Ball(unittest.TestCase):
    def test_extrema_and_sign(self):
        # 固定笛卡尔积，含斜轴、零半径、平行、正交、冠内与冠外方向。
        for v in (3, 3+4j, -4+3j, 1+3j):
            for r in (0, 1, 2):
                for p in (-1, 1, 5, 2+3j, -2+6j):
                    for a in (0, 2, -2, 1j, -3+4j, v, -v, 1j*v):
                        with self.subTest(v=v, r=r, p=p, a=a):
                            lo, hi, g = theory(v, r, p, a)
                            points = rim_stationary(v, r, a)
                            d = [observed(u, p, a)[0] for u in points]
                            self.assertAlmostEqual(lo, min(d), places=11)
                            self.assertAlmostEqual(hi, max(d), places=11)
                            self.assertEqual(g is not None, strict_by_roots(v, r, p, a))
                            for u in points + [v, v+r, v-r, v+1j*r, v-1j*r]:
                                gain = observed(u, p, a)[1]
                                self.assertAlmostEqual(
                                    gain, 2*dot(u, a)*dot(u, u-p-a/2)/abs(u)**2,
                                    places=10)
                                if g is not None:
                                    self.assertGreater(g, 0)
                                    self.assertGreaterEqual(gain + 1e-11, g)

    def test_touching_and_flat(self):
        for v, r, p, a, zero in (
                (3, 1, 1, 2, 2),       # t 最小值零
                (3, 1, 5, -2, 4),      # t 最大值零
                (1+3j, 1, -1, 2, 3j),  # s 最小值零
                (2, 2, 0, 1, 0), (1, 2, 0, 1, 0), (0, 0, 3, 1, 0)):
            self.assertIsNone(theory(v, r, p, a)[2])
            self.assertEqual(observed(zero, p, a)[1], 0.)
            self.assertLessEqual(abs(zero-v), r)
        self.assertEqual(observed(0, 3, 4), (0., 0.))
        # 球恰切原点时文中的保守下界可偏宽，所有非零可行 u 均有正实部。
        self.assertEqual(theory(2, 2, 0, 1), (-1, 1, None))

    def test_counterexamples(self):
        e = 1/64
        for sign in (1, -1):
            self.assertEqual(observed(sign*e, 0, 1)[0], sign)
            self.assertEqual(observed(.5 + sign*e, 0, 1), (1, sign*2*e))
            u = e if sign > 0 else e*1j
            self.assertEqual(observed(u, 1, 1j-1)[1], sign*(1 - 2*e))
        p = .75 + 1j
        self.assertAlmostEqual(abs(p/2 - 1)**2 / abs(p - 1)**2, 41/68)
        self.assertEqual(observed(1, p, -p/2), (-3/8, -21/64))


if __name__ == '__main__':
    unittest.main()
