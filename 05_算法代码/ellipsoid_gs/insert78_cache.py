"""R386. 双目像素事件索引。完整模型与小足迹查询均不依赖训练后端。"""
from dataclasses import dataclass
import numpy as np

if __package__:
    from . import field, propose78 as one
else:
    import field
    import propose78 as one


CUT = 16.
MAX_EVENTS = 20_000_000


def _layout(cam, scene):
    n = field.validate(scene)
    hw = cam.width * cam.height
    if 2*hw*(n+1) >= 2**63:
        raise ValueError("event key overflow")
    uv, cov = one.project(cam, scene)
    if not np.isfinite(uv).all() or not np.isfinite(cov).all():
        raise ValueError("nonfinite projection")
    radius = np.sqrt(CUT * np.diagonal(cov, axis1=-2, axis2=-1))
    size = np.array([cam.width, cam.height])
    lo = np.floor(np.clip(uv-radius, 0, size)).astype(int)
    hi = np.ceil(np.clip(uv+radius+1, 0, size)).astype(int)
    order = np.lexsort((scene['id'], scene['xyz'][:, 2]))
    return (uv, np.linalg.inv(cov), lo, hi, order)


def _events(cam, layout, reverse=False):
    """逐核逐眼，仅在可能有贡献的包围框内求精确 q。像素编号跨两眼。"""
    uv, A, lo, hi, order = layout
    for j in (range(len(order)-1, -1, -1) if reverse else range(len(order))):
        i = order[j]
        for e in (0, 1):
            x, y = lo[i, e]
            w, h = hi[i, e]
            if x >= w or y >= h:
                continue
            a = A[i, e]
            u, v = uv[i, e]
            dx = (np.arange(x, w)-u)[None, :]
            dy = (np.arange(y, h)-v)[:, None]
            q = (a[0, 0]*dx**2 + 2*a[0, 1]*dx*dy + a[1, 1]*dy**2)
            r, c = np.nonzero(q <= CUT)
            pix = (r+y+e*cam.height)*cam.width+c+x
            yield j, i, pix, np.exp(-.5*q[r, c])


def render(cam, scene, bg=.2):
    """另走全场遍历，不使用事件缓存。"""
    if not 0 <= bg <= 1:
        raise ValueError("background")
    out = np.full(2*cam.height*cam.width, bg, dtype=float)
    for _, i, p, g in _events(cam, _layout(cam, scene), True):
        h = scene['alpha'][i]*g
        out[p] += h*(float(scene['gray'][i])-out[p])
    return out.reshape(2, cam.height, cam.width)


@dataclass
class Index:
    cam: field.Rig
    depth: np.ndarray
    key: np.ndarray
    trans: np.ndarray
    suffix: np.ndarray
    end: np.ndarray
    image: np.ndarray
    bg: float

    @property
    def nbytes(self):
        return sum(x.nbytes for x in vars(self).values() if isinstance(x, np.ndarray))

    def query(self, pixel, z):
        """新增 id 总比存量大。同深的旧层全在前。像素可广播到一批查询。"""
        width = self.depth.size+1
        rank = np.searchsorted(self.depth, z, side="right")
        slot = np.searchsorted(self.key, pixel*width+rank)
        # 末尾有哨兵。下一项若属于别的像素，插在本像素所有旧层之后。
        found = self.key[slot]//width == pixel
        return np.where(found, self.trans[slot], self.end[pixel]), np.where(
            found, self.suffix[slot], self.bg)


def build(cam, scene, bg=.2, max_events=MAX_EVENTS):
    """两次正向、一次反向，避免按所有事件做全局排序及大数组的临时拷贝。"""
    if not 0 <= bg <= 1:
        raise ValueError("background")
    layout = _layout(cam, scene)
    order = layout[-1]
    n = len(order)
    length = 2*cam.width*cam.height
    counts = np.zeros(length, dtype=np.int64)
    total = 0
    for _, _, p, _ in _events(cam, layout):
        total += p.size
        if total > max_events:
            raise MemoryError("screen event cap reached, no lossy pruning")
        counts[p] += 1
    starts = np.cumsum(counts)-counts
    pos = starts.copy()
    del counts
    keys = np.full(total+1, length*(n+1), dtype=np.int64)
    prefix = np.ones(total+1)
    tail = np.full(total+1, bg, dtype=float)
    end = np.ones(length)
    base = np.full(length, bg, dtype=float)
    for j, i, p, g in _events(cam, layout):
        slot = pos[p]
        keys[slot] = p*(n+1)+j
        prefix[slot] = end[p]
        end[p] *= 1.-scene['alpha'][i]*g
        pos[p] += 1
    for _, i, p, g in _events(cam, layout, True):
        pos[p] -= 1
        base[p] += scene['alpha'][i]*g*(float(scene['gray'][i])-base[p])
        tail[pos[p]] = base[p]
    if not np.array_equal(pos, starts):
        raise ArithmeticError("support changed")
    return Index(cam, scene['xyz'][order, 2].astype(float), keys, prefix, tail,
                 end, base.reshape(2, cam.height, cam.width), float(bg))


def windows(idx, geom):
    """小批候选。矩形只作向量化载体，椭圆外 g=0，重复边界像素不计分。"""
    c = idx.cam
    uv, S = one.project(c, geom)
    radius = np.ceil(np.sqrt(CUT*np.diagonal(S, axis1=-2, axis2=-1)).max(axis=(0, 1)))
    rx, ry = map(int, radius)
    if max(rx, ry) > 64:
        raise ValueError("oversize candidate, unsupported family")
    dy, dx = np.mgrid[-ry:ry+1, -rx:rx+1].reshape(2, -1)
    x = np.rint(uv[:, :, 0, None]).astype(int)+dx
    y = np.rint(uv[:, :, 1, None]).astype(int)+dy
    u = x-uv[:, :, 0, None]
    v = y-uv[:, :, 1, None]
    A = np.linalg.inv(S)
    q = A[:, :, 0, 0, None]*u*u+2*A[:, :, 0, 1, None]*u*v+A[:, :, 1, 1, None]*v*v
    mask = (q <= CUT) & (x >= 0) & (x < c.width) & (y >= 0) & (y < c.height)
    g = np.where(mask, np.exp(-.5*q), 0.)
    p = np.where(mask, (y+c.height*np.arange(2)[None, :, None])*c.width+x, 0)
    t, b = idx.query(p, geom['xyz'][:, 2, None, None])
    return p, g, t*g, b
