"""R377 独立对照。固定不透明度，投影掉预乘灰度，二分凸函数导数。"""

import numpy as np


def solve(y, x, B, cap):
    """对一维增量 y 拟合 x*(b-a*B)，返回满足 0≤b≤a≤cap 的 a,b,SSE。"""
    y, x, B = (np.asarray(v, dtype=np.float64) for v in (y, x, B))
    cap = float(cap)
    if (y.ndim != 1 or x.shape != y.shape or B.shape != y.shape
            or not all(np.isfinite(v).all() for v in (y, x, B))
            or np.any(x < 0) or not np.isfinite(cap) or cap < 0):
        raise ValueError("需要同形有限向量、非负透射足迹及有限非负上限")
    scale = float(x.max(initial=0.0))
    if not scale or not cap:
        return 0.0, 0.0, float(y @ y)

    # 残差写成正交两项 r+a*scale*h 和 u*(py+scale*(a*q-b))。
    # 平移背景避免常量时的伪曲率。用 u 规范化避免极小足迹的平方下溢。
    u = x / scale
    norm = float(u @ u)
    base = float(B[u.argmax()])
    delta = u * (B - base)
    py, ph = (float(u @ v) / norm for v in (y, delta))
    r, h = y - py*u, delta - ph*u
    q = base + ph
    slope, curvature = float(r @ h), float(h @ h)


    def derivative(a):
        # 剖面 SSE/(2*scale) 的导数。到区间 [0,a] 的平方距离在两折点均可微。
        m = py + (a*scale)*q
        return (slope + (a*scale)*curvature
                + norm*(q*min(m, 0.0) + (q-1)*max(m-a*scale, 0.0)))

    lo, hi = 0.0, cap
    if derivative(lo) >= 0:
        hi = lo
    elif derivative(hi) >= 0:
        for _ in range(80):
            mid = (lo + hi)*0.5
            if mid == lo or mid == hi:
                break
            if derivative(mid) < 0:
                lo = mid
            else:
                hi = mid
    a = hi
    m = py + (a*scale)*q
    b = a if m >= a*scale else max(0.0, m/scale)
    residual = y - x*(b - a*B)
    return a, b, float(residual @ residual)


def tests():
    """自造数据。直接网格搜索与凸目标一阶可行方向检验均不依赖剖面导数。"""
    x = np.array([1., .25, .8, 0.])
    B = np.array([.1, .45, .85, .3])
    flat = np.full_like(x, .5)
    y = x*(.23 - .65*B)
    np.testing.assert_allclose(solve(y, x, B, .95), (.65, .23, 0.), atol=1e-14)
    np.testing.assert_allclose(solve(y*1e-190, x*1e-190, B, .95)[:2], (.65, .23), atol=1e-14)
    assert solve(y, 0*x, B, .95) == solve(y, x, B, 0.) == (0., 0., float(y @ y))
    assert solve(0*y, x, flat, .95) == (0., 0., 0.)
    # 背景常量时 (.25,.25) 和 (.75,.50) 的预测相同，不能唯一恢复透明度。
    np.testing.assert_allclose(solve(.125*x, x, flat, .95), (.25, .25, 0.), atol=1e-14)
    cases = [(y, x, B, .95), (-x, x, B, .15), (x, x, B, .95),
             (-.125*x, x, flat, .95), (y, x, flat + B*1e-9, .95)]
    rng = np.random.default_rng(377)
    for i in range(24):
        n = 1 + i % 8
        cases.append((rng.normal(size=n), rng.random(n), rng.random(n), (.15, .95)[i%2]))
    ia, ib = np.tril_indices(129)
    for y, x, B, cap in cases:
        a, b, err = solve(y, x, B, cap)
        assert 0 <= b <= a <= cap
        r = y - x*(b - a*B)
        np.testing.assert_allclose(err, np.sum(r*r), rtol=1e-14)
        grid = np.linspace(0., cap, 129)
        pred = x*(grid[ib, None] - grid[ia, None]*B)
        assert err <= np.min(np.sum((y-pred)**2, axis=1)) + 1e-12
        # 任意可行方向的一阶增量非负，只需检验指向三个顶点的方向。
        for A, C in ((0., 0.), (cap, 0.), (cap, cap)):
            assert r @ (x*((A-a)*B - (C-b))) >= -1e-12
    return len(cases)


if __name__ == "__main__":
    print(f"通过 {tests()} 组网格及一阶校核")
