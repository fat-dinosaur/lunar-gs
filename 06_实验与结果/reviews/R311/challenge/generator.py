"""R311 模拟三眼相机。render(i) 对接 R286，truth_layers(i) 仅供离线复核。"""

from functools import lru_cache
from operator import index

import numpy as np


_H, _W = 56, 104
_CX, _CY = 51.5, 27.5
_OUTER = 25 / 16
_EPS = 1e-7  # 阴影起点剔除距离，m
_RIGS = ((100., .120), (92., .155), (115., .160), (108., .133))
# 基面 z0, gx, gy, kx, ky，椭圆中心、半轴、坑心与坑缘深度改变量
_GROUND = (
    (2.08, .045, -.024, .035, .021, .09, -.01, .73, .49, -.075, 0.),
    (2.09, -.035, .040, .023, .034, -.13, .015, .60, .44, .140, -.047),
    (2.16, .051, .020, .022, .031, .21, -.045, .55, .38, -.159, 0.),
    (2.11, .030, -.038, .032, .018, .12, .018, .57, .42, .155, -.041),
)
# X, Y, rx, ry, rz, 绕 Z 旋转角，埋入系数
_ROCKS = (
    (),
    ((-.48, .19, .173, .100, .283, 24, -.22),
     (-.38, .21, .098, .123, .191, -11, -.14),
     (.41, -.16, .128, .157, .284, 37, -.25),
     (.51, -.22, .112, .073, .159, 60, -.13),
     (.10, .31, .067, .043, .102, -22, .05)),
    ((-.47, -.08, .145, .212, .339, 12, -.19),
     (-.35, -.18, .112, .085, .255, -31, -.13),
     (-.32, .05, .102, .071, .163, 46, -.05),
     (.27, .13, .094, .148, .231, 11, -.30),
     (.35, .06, .110, .067, .177, 58, -.09),
     (.48, -.25, .049, .081, .118, -30, -.03)),
    ((-.64, .09, .107, .162, .307, 21, -.25),
     (-.54, .15, .093, .076, .180, -13, .07),
     (-.38, -.24, .092, .052, .096, 35, .10),
     (-.16, .10, .123, .172, .324, -24, -.21),
     (-.06, .18, .123, .107, .196, 27, -.15),
     (.14, -.19, .066, .148, .182, 36, -.24),
     (.19, -.11, .062, .076, .113, -38, .02),
     (.38, .03, .136, .116, .262, -50, -.26),
     (.56, .08, .098, .073, .149, 51, -.07),
     (.75, -.18, .099, .165, .263, 38, -.24)),
)


def _id(i):
    i = index(i)
    if not 0 <= i < 8:
        raise ValueError("景号须在 0 至 7 内")
    return i


def _sun(i, j):
    """j 为图像下标。返回归一化世界方向，纯环境光用 None。"""
    if i < 2:
        return None
    az, el = ((18, 14) if i < 4 else
              ((325 if i == 5 and j == 1 else 145), 23) if i < 6 else
              (225, 10 if i == 6 else 62))
    az, el = np.deg2rad((az, el))
    return np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), -np.sin(el)])


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _unit(v):
    return v / np.sqrt(_dot(v, v))[..., None]


# 成像路径。所有实体以 PᵀAP + BᵀP + c ≤ 0 表示，地表另限制分段区间。
@lru_cache(maxsize=4)
def _quadrics(g):
    z, gx, gy, kx, ky, x, y, a, b, c, r = _GROUND[g]
    forms = []
    for t, k in ((c, r-c), (_OUTER*r/(_OUTER-1), -r/(_OUTER-1)), (0., 0.)):
        A = np.diag([kx + k/a**2, ky + k/b**2, 0.])
        B = np.array([gx - 2*k*x/a**2, gy - 2*k*y/b**2, -1.])
        forms.append((A, B, z+t+k*((x/a)**2 + (y/b)**2)))

    for X, Y, rx, ry, rz, deg, bury in _ROCKS[g]:
        q = ((X-x)/a)**2 + ((Y-y)/b)**2
        A, B, d = forms[int(q >= 1) + int(q >= _OUTER)]
        foot = np.array([X, Y, 0.])
        center = np.array([X, Y, foot @ A @ foot + foot @ B + d + rz*bury])
        angle = np.deg2rad(deg)
        u, v = np.cos(angle), np.sin(angle)
        rot = np.array([[u, -v, 0.], [v, u, 0.], [0., 0., 1.]])
        A = rot @ np.diag(np.array([rx, ry, rz])**-2) @ rot.T
        forms.append((A, -2*A @ center, center @ A @ center - 1.))
    return tuple(forms)


def _roots(a, b, c):
    """稳定的二次方程求根，含线性、近零根和相切。无根为正无穷。"""
    disc = b*b - 4*a*c
    v = -.5*(b + np.copysign(np.sqrt(np.maximum(disc, 0.)), b))
    t = np.full_like(disc, np.inf)
    w = t.copy()
    np.divide(v, a, out=t, where=(a != 0) & (disc >= 0))
    np.divide(c, v, out=w, where=(v != 0) & (disc >= 0))
    return t, w


def _trace(g, eye, ray, t_min=0.):
    """光线 eye+t*ray。相机的 t 是 Z，单位光向量的 t 是射线距离。"""
    *_, x, y, a, b, _, _ = _GROUND[g]
    n = np.broadcast_shapes(eye.shape, ray.shape)[:-1]
    depth = np.full(n, np.inf)
    member = np.full(n, -1, dtype=np.int16)
    for j, (A, B, c) in enumerate(_quadrics(g)):
        m = np.einsum("...i,ij->...j", eye, A)
        k = _dot(ray, np.einsum("...i,ij->...j", ray, A))
        for t in _roots(k, _dot(2*m + B, ray), _dot(m + B, eye) + c):
            use = (t > t_min) & (t < depth)
            if j < 3:
                # 仅当前分段上的根有效。画外不裁剪表面或投影。
                step = np.where(use, t, 0.)
                q = ((eye[..., 0] + step*ray[..., 0] - x)/a)**2
                q += ((eye[..., 1] + step*ray[..., 1] - y)/b)**2
                use &= (q < 1, (q >= 1) & (q < _OUTER), q >= _OUTER)[j]
            depth[use], member[use] = t[use], j
    return depth, member


def _normal(g, xyz, member):
    if (member < 0).any():
        raise ValueError("相机射线未命中")
    normal = np.empty_like(xyz)
    for j, (A, B, _) in enumerate(_quadrics(g)):
        mask = member == j
        normal[mask] = 2*xyz[mask] @ A + B
    return _unit(normal)


def _albedo(i, xyz):
    if i == 1:
        return np.full(xyz.shape[:-1], .5)
    rng = np.random.Generator(np.random.PCG64([311, i//2, 0]))
    wave = _unit(rng.standard_normal((32, 3)))
    wave *= 2*np.pi/np.geomspace(.03, .42, 32)[:, None]
    field = np.zeros(xyz.shape[:-1])
    for k, phase in zip(wave, rng.uniform(0, 2*np.pi, len(wave))):
        field += np.sin(_dot(xyz, k) + phase)
    return .5 + .33*np.tanh(field/4.)


def _image(i, j):
    g = i//2
    f, b = _RIGS[g]
    u = (np.arange(4*_W)+.5)/4 - .5
    v = (np.arange(4*_H)+.5)/4 - .5
    x, y = np.meshgrid((u-_CX)/f, (v-_CY)/f)
    ray = np.stack([x, y, np.ones_like(x)], axis=-1)
    eye = np.array([0., 0., 0.])
    eye[0] = (0., -b, b)[j]
    depth, member = _trace(g, eye, ray)
    xyz = eye + ray*depth[..., None]
    albedo = _albedo(i, xyz)
    sun = _sun(i, j)
    if sun is None:
        light = .88
    else:
        cosine = np.maximum(0., _dot(_normal(g, xyz, member), sun))
        if i != 3:
            mask = cosine > 0
            hits, _ = _trace(g, xyz[mask], sun, _EPS)
            cosine[mask] *= np.isinf(hits)
        light = .21 + .86*cosine
    signal = (albedo*light).reshape(_H, 4, _W, 4).mean(axis=(1, 3))
    rng = np.random.Generator(np.random.PCG64([311, g, 1, j]))
    raw = signal + rng.uniform(-.0015, .0015, signal.shape)
    return raw.clip(0, 1), np.count_nonzero((raw < 0) | (raw > 1))

# 真值路径。只复用物理参数，既不读图也不调用成像器的曲面、求根或法线。
def _height(g, x, y):
    z, gx, gy, kx, ky, x0, y0, a, b, c, r = _GROUND[g]
    q = ((x-x0)/a)**2 + ((y-y0)/b)**2
    return (z + (gx+kx*x)*x + (gy+ky*y)*y
            + np.interp(q, [0., 1., _OUTER], [c, r, 0.]))


def _sphere(g, rock, p, *, vector=False):
    """独立展开椭球到单位球的变换。"""
    x, y, rx, ry, rz, deg, burial = rock
    u, v, w = np.moveaxis(p, -1, 0)
    if not vector:
        u, v, w = u-x, v-y, w-(_height(g, x, y) + burial*rz)
    theta = np.deg2rad(deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([(c*u+s*v)/rx, (c*v-s*u)/ry, w/rz], axis=-1)


def _reference(g, s, u, v):
    """以地表残差与单位球内外二分，分别返回轴向深度和首交实体。"""
    f, b = _RIGS[g]
    dx, dy = (u-_CX)/f, (v-_CY)/f
    x = -s*b
    lo, hi = np.full_like(dx, 1.4), np.full_like(dx, 3.)
    if (lo >= _height(g, x+lo*dx, lo*dy)).any() or (hi <= _height(g, x+hi*dx, hi*dy)).any():
        raise ValueError("地表根超出预登记区间")
    for _ in range(45):
        mid = (lo + hi)*.5
        inside = mid >= _height(g, x+mid*dx, mid*dy)
        lo, hi = np.where(inside, lo, mid), np.where(inside, mid, hi)
    best = (lo + hi)*.5
    owner = np.zeros(dx.shape, dtype=np.int16)
    direction = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
    for k, rock in enumerate(_ROCKS[g], 1):
        origin = _sphere(g, rock, np.array([x, 0., 0.]))
        ray = _sphere(g, rock, direction, vector=True)
        closest = -_dot(origin, ray)/_dot(ray, ray)
        test = origin + closest[..., None]*ray
        hit = (closest > 0.) & (_dot(test, test) <= 1.)
        if not hit.any():
            continue
        hi = closest[hit]
        lo = np.zeros_like(hi)
        ray = ray[hit]
        for _ in range(45):
            mid = (lo + hi)*.5
            p = origin + mid[:, None]*ray
            inside = _dot(p, p) <= 1.
            lo, hi = np.where(inside, lo, mid), np.where(inside, mid, hi)
        t = (lo + hi)*.5
        owner[hit] = np.where(t < best[hit], k, owner[hit])
        best[hit] = np.minimum(best[hit], t)
    return best, owner


def _reference_normal(g, xyz, owner):
    _, gx, gy, kx, ky, x0, y0, a, b, c, r = _GROUND[g]
    x, y, z = np.moveaxis(xyz, -1, 0)
    q = ((x-x0)/a)**2 + ((y-y0)/b)**2
    coef = np.where(q < 1., r-c, np.where(q < _OUTER, -r/(_OUTER-1), 0.))
    nx = gx + 2*kx*x + 2*coef*(x-x0)/a**2
    ny = gy + 2*ky*y + 2*coef*(y-y0)/b**2
    normal = np.stack([nx, ny, -np.ones_like(z)], axis=-1)
    for k, rock in enumerate(_ROCKS[g], 1):
        mask = owner == k
        axes = _sphere(g, rock, np.eye(3), vector=True)
        normal[mask] = _sphere(g, rock, xyz[mask]) @ axes.T
    return _unit(normal)


def _terrain_shadows(g, p, sun):
    """独立验光。分段找高度残差最小值，不计算交点深度。"""
    z0, gx, gy, kx, ky, x0, y0, a, b, c, r = _GROUND[g]
    floor = z0-gx**2/(4*kx)-gy**2/(4*ky)+min(c, r, 0.)
    x, y, z = p.T
    # 此后光线已高于全局地表。q 的两个阈值各有至多两个过点。
    end = np.maximum((z-floor+.01)/-sun[2], _EPS)
    w = (p[:, :2]-[x0, y0]) / [a, b]
    d = sun[:2] / [a, b]
    closest = -_dot(w, d)/_dot(d, d)
    sep = w + closest[:, None]*d
    q_min = _dot(sep, sep)
    breaks = [np.full_like(end, _EPS), end]
    for q in (1., _OUTER):
        radius = np.sqrt(np.maximum(q-q_min, 0.)/_dot(d, d))
        breaks.extend([np.clip(closest-radius, _EPS, end),
                       np.clip(closest+radius, _EPS, end)])
    knots = np.sort(np.stack(breaks), axis=0)

    def gap(t):
        return _height(g, x+t*sun[0], y+t*sun[1]) - (z+t*sun[2])

    first, last = knots[:-1], knots[1:]
    mid = .5*(first+last)
    left, center, right = gap(first), gap(mid), gap(last)
    # 在区间局部坐标 [-1,1] 上恢复二次曲线，凹段只需端点。
    denom = left + right - 2*center
    offset = np.zeros_like(mid)
    np.divide(.5*(left-right), denom, out=offset, where=denom > 0)
    t = mid + .5*(last-first)*offset.clip(-1, 1)
    return ((left <= 0) | (right <= 0) | (gap(t) <= 0)).any(axis=0)


def _lighting(g, xyz, normal, sun):
    """三层互斥，分别为背光、被地表挡、仅被石块挡。"""
    layers = np.zeros((3, *xyz.shape[:-1]), dtype=bool)
    if sun is None:
        return layers
    layers[0] = _dot(normal, sun) <= 0.
    front = ~layers[0]
    p = xyz[front]
    ground = _terrain_shadows(g, p, sun)
    rock_hit = np.zeros(len(p), dtype=bool)
    for rock in _ROCKS[g]:
        origin = _sphere(g, rock, p)
        ray = _sphere(g, rock, sun, vector=True)
        near = np.maximum(-_dot(origin, ray)/_dot(ray, ray), _EPS)
        test = origin + near[:, None]*ray
        rock_hit |= _dot(test, test) <= 1.
    layers[1, front], layers[2, front] = ground, rock_hit & ~ground
    return layers


def _edge(d):
    jump = np.zeros_like(d, dtype=bool)
    for axis in (0, 1):
        a = np.moveaxis(jump, axis, 0)
        mask = np.abs(np.diff(np.moveaxis(d, axis, 0), axis=0)) >= 1.
        a[:-1] |= mask
        a[1:] |= mask
    return np.lib.stride_tricks.sliding_window_view(np.pad(jump, 1), (3, 3)).any((-2, -1))


def _geometry(g):
    f, b = _RIGS[g]
    v, u = np.indices((_H, _W), dtype=np.float64)
    z, owner = _reference(g, 0, u, v)
    xyz = np.stack([(u-_CX)*z/f, (v-_CY)*z/f, z], axis=-1)
    d = (f*b)/z
    side_u = np.stack([u+d, u-d])
    in_frame = (side_u >= 0.) & (side_u <= _W-1)
    side_z = np.zeros_like(side_u)
    side_owner = np.full_like(side_u, -1, dtype=np.int16)
    for j, s in enumerate((1, -1)):
        ok = in_frame[j]
        side_z[j, ok], side_owner[j, ok] = _reference(g, s, side_u[j, ok], v[ok])
    visible = in_frame & (abs(side_z - z) <= 1e-8)
    return dict(disparity=d, visible=visible, edge=_edge(d), xyz=xyz, owner=owner,
                side_u=side_u, in_frame=in_frame, side_z=side_z, side_owner=side_owner,
                occluded=in_frame & ~visible)


def truth_layers(i):
    """仅评分端使用。所有分眼光照层都在同一中心物点求值，含未被侧眼看到的点。"""
    i = _id(i)
    g = i//2
    data = _geometry(g)
    xyz = data["xyz"]
    n = _reference_normal(g, xyz, data["owner"])
    slope = np.rad2deg(np.arccos((-n[..., 2]).clip(-1, 1)))
    first = _lighting(g, xyz, n, _sun(i, 0))
    plus = _lighting(g, xyz, n, _sun(i, 1)) if i == 5 else first
    backlit, terrain, rocks = np.stack([first, plus, first], axis=1)
    data.update(normal=n, slope_deg=slope, backlit=backlit,
                terrain_blocked=terrain, rock_only_blocked=rocks,
                cast=(terrain | rocks) & (i != 3))
    return data


def inputs(i):
    """盲测打包入口，仅生成三个视角的灰度图和相机参数。"""
    i = _id(i)
    f, b = _RIGS[i//2]
    camera = dict(f=f, b=b, cx=_CX, cy=_CY)
    images = np.stack([_image(i, j)[0] for j in range(3)])
    return images, camera


def render(i):
    """返回三眼图像、相机四个数值、评分真值三层。算法端只能使用前两项。"""
    i = _id(i)
    images, camera = inputs(i)
    layers = _geometry(i//2)
    return images, camera, {k: layers[k] for k in ("disparity", "visible", "edge")}
