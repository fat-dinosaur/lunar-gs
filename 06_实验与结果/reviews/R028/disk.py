"""平面圆与 P1 三角面的面积、一阶矩和绝对差积分。坐标单位 m，南为 y 正向。"""
from functools import lru_cache
from math import pi

import numpy as np

ROW, COL = np.indices((97, 97))
E, S = (COL-48)*2., (ROW-48)*2.
XY = np.stack((E.ravel(), S.ravel()), axis=-1)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def det(u, v):
    return u[..., 0]*v[..., 1]-v[..., 0]*u[..., 1]


def dot(u, v):
    return np.einsum("...i,...i->...", u, v)


def moments(xyz, r):
    """N 个逆时针三角形与盘相交所得 ∫1,∫x,∫y。边上的线段和圆弧扇区有向相加。"""
    a = xyz.reshape(-1, 2)
    b = np.roll(xyz, -1, axis=1).reshape(-1, 2)
    u = b-a
    length2 = dot(u, u)
    # 将有向边在与圆周的两个交点截断。相切或无交时只细分，不改变积分。
    denom = np.where(length2 > 0, length2, 1.)
    mid = -dot(a, u)/denom
    span = np.sqrt(np.maximum(r*r*length2-det(a, u)**2, 0.))/denom
    t = np.stack([mid-span, mid+span], axis=-1).clip(0., 1.)
    p, q = (a+f[:, None]*u for f in t.T)
    out = np.zeros((len(a), 3))
    for x, y in ((a, p), (p, q), (q, b)):
        cross = det(x, y)
        inner = dot(x+y, x+y) <= 4*r*r
        out[inner, 0] += cross[inner]/2
        out[inner, 1:] += (x[inner]+y[inner])*cross[inner, None]/6
        outer = ~inner
        v, w = x[outer], y[outer]
        angle = np.arctan2(cross[outer], dot(v, w))
        out[outer, 0] += .5*r*r*angle
        rays = w/np.linalg.norm(w, axis=1)[:, None]-v/np.linalg.norm(v, axis=1)[:, None]
        out[outer, 1:] += (r**3/3)*rays[:, ::-1]*[1, -1]
    return out.reshape(-1, 3, 3).sum(axis=1)


class Disk:
    def __init__(self, diameter):
        self.radius = diameter/2.
        self.mass = pi*self.radius**2
        # NW→SE，按 x,y 正向排序，三顶点顺序一致。
        corner = (ROW*97+COL)[:-1, :-1].ravel()
        idx = np.concatenate((corner[:, None]+[0, 1, 98], corner[:, None]+[0, 98, 97]))
        tri = XY[idx]
        keep = np.all((tri.min(axis=1) < self.radius) & (tri.max(axis=1) > -self.radius), axis=1)
        idx, tri = idx[keep], tri[keep]
        mom = moments(tri, self.radius)
        # 仅为固定 2 m 网格、整数直径 30/40/50 去除几何零面积的消去噪声。
        check(mom[:, 0].min() > -1e-10, "负面积")
        valid = mom[:, 0] > 1e-10
        self.tri, self.idx = tri[valid], idx[valid]
        design = np.concatenate([np.ones((*self.idx.shape, 1)), self.tri], axis=2)
        self.inverse = np.linalg.inv(design)
        w = np.einsum("ni,nij->nj", mom[valid], self.inverse)
        check(w.min() >= -1e-10, "负 P1 权重")
        self.w = np.maximum(0., w)/self.mass
        self.kernel = np.bincount(self.idx.ravel(), weights=self.w.ravel(), minlength=9409)
        self.interior = (dot(self.tri, self.tri) <= self.radius**2).all(axis=1)
        check(abs(self.kernel.sum()-1) < 1e-12 and np.max(abs(self.kernel@XY)) < 1e-11, "质量或质心")
        self.nodes = np.flatnonzero(self.kernel > 0)
        self.inside = np.hypot(E, S) <= self.radius

    def signed(self, z):
        data = z.ravel()[self.nodes]
        check(np.isfinite(data).all(), "盘内有无效节点")
        return float(self.kernel[self.nodes]@data)

    def absolute(self, z):
        """返回有符号平均、逐三角 Jensen 下界、真实平均绝对值和逐顶点 Jensen 上界。"""
        f = z.ravel()[self.idx]
        check(np.isfinite(f).all(), "绝对差盘缺测")
        signed = dot(self.w, f)
        total = np.abs(signed)
        lower, upper = total.sum(), dot(self.w, abs(f)).sum()
        mix = np.flatnonzero((f.min(axis=1) < 0) & (f.max(axis=1) > 0))
        if mix.size:
            rows = f[mix]
            # 孤立异号顶点（含一个零时取正端），由两条零交边截出小三角。
            pos = (rows > 0).sum(axis=1) == 1
            j = np.where(pos, rows.argmax(axis=1), rows.argmin(axis=1))
            cyclic = (j[:, None]+np.arange(3)) % 3
            a, b, c = np.take_along_axis(rows, cyclic, axis=1).T
            u, v = a/(a-b), a/(a-c)
            # 完全在盘内时，小三角面积为 2uv，线性均值为 a/3。
            small = 2*u*v*a/3/self.mass
            cut = ~self.interior[mix]
            if cut.any():
                indices = mix[cut]
                x, y, z0 = np.moveaxis(self.tri[indices[:, None], cyclic[cut]], 1, 0)
                sub = np.stack([x, x+u[cut, None]*(y-x), x+v[cut, None]*(z0-x)], axis=1)
                coef = np.einsum("nij,nj->ni", self.inverse[indices], f[indices])
                small[cut] = dot(coef, moments(sub, self.radius))/self.mass
            total[mix] = np.sign(a)*(2*small-signed[mix])
        avg = total.sum()
        check(total.min() > -1e-10 and lower-1e-10 <= avg <= upper+1e-10, "积分上下界")
        # 先验证独立界，再消除纯舍入引起的极小负相消量。
        value = float(signed.sum())
        lower = max(abs(value), float(lower))
        avg = max(lower, float(avg))
        return value, lower, avg, max(avg, float(upper))


@lru_cache(None)
def disk(diameter=40):
    check(diameter in (30, 40, 50), "非登记直径")
    return Disk(diameter)
