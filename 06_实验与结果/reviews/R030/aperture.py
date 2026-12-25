"""R030　任意亚格点 D5 圆盘在 P1 差场上的有符号及绝对值积分。仅处理调用方内存数组。"""
from dataclasses import dataclass
from math import atan2, ceil, floor, fsum, hypot, pi, sqrt

import numpy as np

N, MID, STEP, RADIUS = 129, 64, 1.5, 2.5
TOL = 1e-9*sqrt(2)*STEP
MASS = pi*RADIUS**2
SOUTH, EAST = (np.indices((N, N))-MID)*STEP


@dataclass(frozen=True)
class Integral:
    signed: float
    amplitude: float
    lower: float
    upper: float


def clearance(mask, center):
    """无效节点删去与之接壤的闭方格，外界取最外层格心的开正方形。"""
    if mask.shape != (N, N) or mask.dtype.kind != "b" or not np.isfinite(center).all():
        raise ValueError("掩膜或盘心")
    x, y = center
    edge = MID*STEP-max(abs(x), abs(y))
    dx = np.maximum(abs(EAST[~mask]-x)-STEP, 0.)
    dy = np.maximum(abs(SOUTH[~mask]-y)-STEP, 0.)
    return float(np.hypot(dx, dy).min(initial=edge))


def edge_moment(a, b):
    """有向边与原点组成的三角形截于圆盘，返回面积及 x,y 一阶矩。"""
    x, y = a
    dx, dy = b[0]-x, b[1]-y
    ll = dx*dx+dy*dy
    if ll == 0:
        return (0., 0., 0.)
    cross = x*dy-y*dx
    disc = RADIUS**2*ll-cross**2
    cuts = [0., 1.]
    if disc >= 0:
        offset = -(x*dx+y*dy)
        cuts.extend(t for t in ((offset-sqrt(disc))/ll, (offset+sqrt(disc))/ll) if 0 < t < 1)
        cuts.sort()
    area = mx = my = 0.
    for lo, hi in zip(cuts, cuts[1:]):
        if hi <= lo:
            continue
        u, v = x+lo*dx, y+lo*dy
        p, q = x+hi*dx, y+hi*dy
        det = u*q-v*p
        if hypot(u+p, v+q) <= 2*RADIUS:
            area += det/2
            mx += (u+p)*det/6
            my += (v+q)*det/6
        else:
            area += RADIUS**2*atan2(det, u*p+v*q)/2
            mx += RADIUS**3*(q/hypot(p, q)-v/hypot(u, v))/3
            my += RADIUS**3*(u/hypot(u, v)-p/hypot(p, q))/3
    return area, mx, my


def polygon(vertices):
    pieces = [edge_moment(vertices[j-1], p) for j, p in enumerate(vertices)]
    return np.array([fsum(items) for items in zip(*pieces)])


def positive_part(tri, values):
    """线性函数非负半平面裁剪三角形。交点仍使用原三角面的仿射系数。"""
    vertices = []
    for i, end in enumerate(tri):
        start = tri[i-1]
        x, y = values[i-1], values[i]
        if (x > 0) != (y > 0):
            vertices.append(start+(end-start)*(x/(x-y)))
        if y > 0:
            vertices.append(end)
    return vertices


def integral(field, mask, center):
    """完整盘需四角有效，即使某个三角形可单独插值也不豁免。缺测返回 None。"""
    if field.shape != (N, N) or not np.isfinite(field[mask]).all():
        raise ValueError("不完整的共同域差场")
    if clearance(mask, center) <= RADIUS+TOL:
        return None
    x, y = map(float, center)

    def cells(z):
        return range(MID+floor((z-RADIUS)/STEP), MID+ceil((z+RADIUS)/STEP))

    pieces = []
    for row in cells(y):
        for col in cells(x):
            x0, y0 = (col-MID)*STEP-x, (row-MID)*STEP-y
            if hypot(max(x0, -x0-STEP, 0.), max(y0, -y0-STEP, 0.)) >= RADIUS:
                continue
            ii = np.array([row, row, row+1, row+1])
            jj = np.array([col, col+1, col+1, col])
            if not mask[ii, jj].all():
                raise ValueError("盘覆盖无效格")
            xy = np.column_stack([EAST[ii, jj]-x, SOUTH[ii, jj]-y])
            z = np.asarray(field[ii, jj], float)
            for corners in ([0, 1, 2], [0, 2, 3]):
                tri, f = xy[corners], z[corners]
                moments = polygon(tri)
                matrix = np.column_stack([np.ones(3), tri])
                w = np.linalg.solve(matrix.T, moments)
                if min(w) < -1e-10:
                    raise ArithmeticError("负重心权重")
                signed = float(w@f)
                if f.min() < 0 < f.max():
                    positive = polygon(positive_part(tri, f))
                    plus = float(positive@np.linalg.solve(matrix, f))
                    unsigned = 2*plus-signed
                else:
                    unsigned = abs(signed)
                pieces.append((float(moments[0]), signed, unsigned, abs(signed), float(w@abs(f))))
    area, d, a, lo, hi = (fsum(v) for v in zip(*pieces))
    scale = max(MASS, abs(hi))
    if abs(area-MASS) > 1e-9 or lo-a > 1e-10*scale or a-hi > 1e-10*scale:
        raise ArithmeticError("面积或绝对值积分上下界")
    lo = max(abs(d), lo)
    a = max(a, lo)
    return Integral(d/MASS, a/MASS, lo/MASS, max(a, hi)/MASS)


def point_value(z, center):
    """同一西北至东南对角线下的 P1 点值。只对已验证完整盘调用。"""
    x, y = [MID+c/STEP for c in center]
    i, j = floor(x), floor(y)
    u, v = x-i, y-j
    return float((1-max(u, v))*z[j, i]+min(u, v)*z[j+1, i+1]
                 +max(u-v, 0)*z[j, i+1]+max(v-u, 0)*z[j+1, i])


def station_amplitudes(beams, heights, common, control):
    """已核过身份的单站内存对象。仅复核共同支持、P1 差及幅度，不访问文件。"""
    from pairs import GS, METHODS, CONTROLS, require
    require(control in CONTROLS and set(heights) == set(METHODS), "六方法")
    require(len({p.site for p in beams}) == 1 and len({p.key for p in beams}) == len(beams), "单站")
    require(common.shape == (N, N) and common.dtype.kind == "b", "共同掩膜")
    for h in heights.values():
        require(h.shape == common.shape and np.isfinite(h[common]).all(), "共同域中缺高度")
    delta = heights["gs"].astype(float)-heights[control].astype(float)
    out = {}
    j = METHODS.index(control)
    for b in beams:
        part = integral(delta, common, b.es)
        require((part is not None) == (b.disc is not None), "盘资格")
        if part is None:
            continue
        require(b.point is not None and abs(point_value(delta, b.es)-(b.point[GS]-b.point[j])) <= 1.e-8,
                "亚格点差")
        d = b.disc[GS]-b.disc[j]
        require(abs(part.signed-d) <= 1.e-8, "盘均值差")
        # 防止回执绝对高程相减产生的舍入让 A 略小于 C。
        out[b.key] = max(part.amplitude, abs(d))
    return out
