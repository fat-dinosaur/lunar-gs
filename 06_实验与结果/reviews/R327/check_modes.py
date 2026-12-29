"""用独立端点枚举与凸二次的全局切面复核低维标定。"""
import sys
from pathlib import Path
from fractions import Fraction as F
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modes import calibrated
from joint import mae_crossing, mse, mae


def peak():
    # 从五列直接取差，复查三点例。每条边和每灯同权。
    scan = (-20, 40, -20)
    v = (-1, 2, -1)
    raw, post = ((-54, 48, 6), (6, 48, -54)), ((-37, 24, 13), (13, 24, -37))

    def d(x, k):
        return (x[k+1]-scan[k+1])-(x[k]-scan[k])

    rows = [(i, i+1, d(x, i), d(y, i), 1) for x, y in zip(raw, post) for i in (0, 1)]
    c = mae_crossing(rows, 3)
    assert c.start == -5 and c.tie_radius == c.strict_inf == 3
    for delta in (0, F(157, 144), F(157, 108), 2, 3, 4, 6, 16):
        b = [(-delta, delta)]*3
        full = calibrated(rows, scan, [(delta, 0, 0), (0, delta, 0), (0, 0, delta)])
        assert tuple(z.value for z in full.mse) == (157-144*delta, 157+144*delta)
        assert [z.value for z in full.mse] == [z.value for z in mse(rows, b)]
        assert [z.value for z in full.mae] == [z.value for z in mae(rows, b)]
        assert full.mae[1].value == max(F(-5), 2*delta-6)
        m = calibrated(rows, scan, [[F(j*delta, 2) for j in v]])
        assert tuple(z.value for z in m.mse) == (157-108*delta, 157+108*delta)
        assert m.mae[1].value == max(F(-5), F(3*delta, 2)-6)
        assert m.update_max.value < 0 and m.post_min.value > 0
        assert (m.cost_min.value > 0) == (delta < 4)
        assert (m.cost_min.value == 0) == (delta == 4)
        # 同一约束用三个独立端点加两条等式再算
        signed = [(tuple(s*x for x in y), 0)
                  for y in ((1, 1, 1), (-1, 0, 1)) for s in (-1, 1)]
        z = calibrated(rows, scan, [(delta, 0, 0), (0, delta, 0), (0, 0, delta)],
                       restrictions=signed)
        assert m == z
    # 已知真值中心抬至 28v，允许 a 在 [24,32]，响应从不足或恰好走向更不足
    r = calibrated(rows, scan, [[4*j for j in v]], center=[8*j for j in v])
    assert r.headroom_min.value == 0 and r.post_min.value > 0
    assert r.update_max.value < 0 < r.cost_min.value
    print("peak: unrestricted MSE=157/144 MAE=3, affine removed MSE=157/108 MAE=4")
    print("peak: response cost threshold=4 with affine removed")


def supporting_planes():
    # 正方形截角，多一维任意常量。以独立给出的可行极点验目标值与一阶条件
    scan = [4, 6, 5]
    modes = [(1, 0, 0), (0, 1, 0), (2, 2, 2)]
    verts = [(x+2*z, y+2*z, 2*z) for x, y in ((-1, -1), (1, -1),
              (1, 0), (0, 1), (-1, 1)) for z in (-1, 1)]
    count = 0
    for i, j in product((-4, 0, 1, 2, 4), repeat=2):
        rows = [(0, 1, i, j, 3), (1, 2, j, i, 2), (2, 0, -i-j, -i-j, 1)]
        r = calibrated(rows, scan, modes, restrictions=[((1, 1, 0), 1)])
        for m, hit in [(1, r.headroom_min), (2, r.cost_min)]:
            h = hit.h
            assert all(-1 <= x <= 1 for x in (h[0]-h[2], h[1]-h[2], h[2]/2))
            assert h[0]+h[1]-2*h[2] <= 1
            value, deriv = 0, [0]*len(verts)
            for a, b, raw, post, w in rows:
                q = scan[b]-scan[a]
                t = q+h[b]-h[a]
                x = m*q+raw+(m-1)*post
                value += F(w, 6)*t*(m*t-x)
                for k, corner in enumerate(verts):
                    deriv[k] += F(w, 6)*(2*m*t-x)*(corner[b]-corner[a]-h[b]+h[a])
            assert value == hit.value and min(deriv) >= 0
            count += 1
    assert calibrated(rows, scan, []).mae == mae(rows, [(0, 0)]*3)
    try:
        calibrated(rows, scan, modes, restrictions=[((1, 0, 0), -2)])
    except ValueError:
        pass
    else:
        raise AssertionError("空标定未拒绝")
    print("supporting planes verified", count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需要启用断言")
    peak()
    supporting_planes()
    print("OK")
