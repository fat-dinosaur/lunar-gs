"""R373 · 屏幕不透明度、任意中心排序权重与有限步高差上界。"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

if __package__:
    from . import recenter76 as r76
else:
    import recenter76 as r76


def plane_moments(left, right):
    """只从双眼边际求保序薄面的一阶 (u,v,d) 矩，供同信息对手使用。"""
    a, b = left[:, 1, 1], right[:, 1, 1]
    if np.any(a <= 0) or not np.allclose(a, b, atol=1e-10, rtol=1e-9):
        raise ValueError("incompatible rows")
    p, q = left[:, 0, 1]/a, right[:, 0, 1]/b
    l = left[:, 0, 0]-a*p*p
    r = right[:, 0, 0]-b*q*q
    if np.any(l <= 0) or np.any(r <= 0):
        raise ValueError("degenerate footprint")
    k = np.sqrt(r/l)
    jac = np.broadcast_to(np.eye(3, 2), (len(a), 3, 2)).copy()
    jac[:, 2] = np.column_stack((1-k, p*k-q))
    return jac @ left @ jac.swapaxes(1, 2)


def splats(rig, state, eye=0, sheet=False):
    """枚举正的逐像素 α，不实行提前退出。与 R370 共用像素和截断定义。"""
    coords, cov = r76.project(rig, state)
    right = np.array([[1., 0., -1.], [0., 1., 0.]])
    if sheet:
        cov = plane_moments(cov[:, :2, :2], right @ cov @ right.T)
    uv = coords @ right.T if eye else coords[:, :2]
    S = (right @ cov @ right.T if eye else cov[:, :2, :2]) + .3*np.eye(2)
    inv = np.linalg.inv(S)
    h, w = rig.height, rig.width
    spread = np.sqrt(2*np.log(np.maximum(1., 255*state["alpha"].astype(float)))[:, None]
                     * S.diagonal(axis1=1, axis2=2))
    rows, cols, values = [], [], []
    for i, ((u, v), (rx, ry), coeff) in enumerate(zip(uv, spread, inv, strict=True)):
        if state["alpha"][i] < 1/255:
            continue
        x0, x1 = max(0, int(np.ceil(u-rx))), min(w, int(np.floor(u+rx))+1)
        y0, y1 = max(0, int(np.ceil(v-ry))), min(h, int(np.floor(v+ry))+1)
        if x1 <= x0 or y1 <= y0:
            continue
        x, y = np.arange(x0, x1)-u, np.arange(y0, y1)[:, None]-v
        r2 = x*x*coeff[0, 0]+2*x*y*coeff[0, 1]+y*y*coeff[1, 1]
        alpha = np.minimum(.99, state["alpha"][i]*np.exp(-.5*r2))
        iy, ix = np.where(alpha >= 1/255)
        if len(ix):
            rows.append((iy+y0)*w+ix+x0)
            cols.append(np.full(len(ix), i, dtype=np.int32))
            values.append(alpha[iy, ix])
    shape = h*w, len(uv)
    if not rows:
        return sparse.csr_matrix(shape, dtype=float)
    return sparse.csr_matrix((np.concatenate(values),
                              (np.concatenate(rows), np.concatenate(cols))), shape=shape)


def ordered(raw, z, ids):
    """像素内先按轴深、再按 ID；返回归一权、覆盖、局部不可跨越的顺序边。"""
    indices = raw.indices
    count = np.diff(raw.indptr)
    px = np.repeat(np.arange(len(count)), count)
    sort = np.lexsort((ids[indices], z[indices], px))
    k, a = indices[sort], raw.data[sort]
    # 一条像素射线一条独立前缀积，按长度分组，填充空间小于两倍有效数。
    contribution = np.empty_like(a)
    n = 1
    while n < 2*count.max(initial=0):
        take = np.flatnonzero((count > n//2) & (count <= n))
        if len(take):
            offset = np.arange(n)
            valid = offset < count[take, None]
            pos = raw.indptr[take, None]+offset
            pos[~valid] = 0
            val = a[pos]
            val[:, 1:] *= np.cumprod(1-val[:, :-1], axis=1)
            contribution[pos[valid]] = val[valid]
        n *= 2
    total = np.bincount(px, weights=contribution, minlength=len(count))
    matrix = sparse.csr_matrix((contribution/total[px], (px, k)), shape=raw.shape)
    same = px[1:] == px[:-1]
    pairs = np.column_stack((k[:-1][same], k[1:][same]))
    return matrix, total, pairs


def edges(domain):
    """固定域内的 x、y 相邻像素，间距均为 1 px。"""
    index = np.arange(domain.size).reshape(domain.shape)
    pairs = []
    for axis in (0, 1):
        d, i = (np.moveaxis(x, axis, 0) for x in (domain, index))
        good = d[:-1] & d[1:]
        pairs.append(np.column_stack((i[:-1][good], i[1:][good])))
    return np.concatenate(pairs, axis=0)


@dataclass
class System:
    raw: sparse.csr_matrix
    A: sparse.csr_matrix
    total: np.ndarray
    z: np.ndarray
    ids: np.ndarray
    domain: np.ndarray
    edges: np.ndarray
    overlap: np.ndarray

    def active_order(self, x):
        return ordered(self.raw, self.z+x, self.ids)[0]

    def bounds(self, x, actual_order=None):
        """每条边的两个方向上界。允许任意核改变前后次序。"""
        if actual_order is None:
            actual_order = self.active_order(x)
        p, q = self.edges.T
        linear = self.A @ x
        exact = actual_order @ (self.z+x) - self.A @ self.z
        return np.r_[linear[p]-exact[q], linear[q]-exact[p]]


def system(rig, state, sheet=False):
    raw = splats(rig, state, sheet=sheet)
    z, ids = state["xyz"][:, 2].astype(float), state["id"]
    A, total, pairs = ordered(raw, z, ids)
    domain = total.reshape(rig.height, rig.width) >= .2
    return System(raw, A, total, z, ids, domain, edges(domain), np.unique(pairs, axis=0))
