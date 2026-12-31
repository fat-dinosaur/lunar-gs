"""R387 原生双目完整场。米，左相机系，整数像元中心，正向修正视差 D。"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.nn.functional import normalize

if __package__:
    from .field import Rig, KEYS, validate, covariance
else:
    from field import Rig, KEYS, validate, covariance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"stereo_gs"))
import render41

PARAMS = ("p", "q", "s", "a", "c")
RATES = (.035, .006, .018, .04, .035)
META = KEYS[5:]
DIMS = (3, 4, 3, 1, 1)


def need(test, why):
    if not test:
        raise ValueError(why)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda").contiguous()


def array(t):
    return t.detach().cpu().numpy().copy()


@dataclass(frozen=True)
class Stereo:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    base: float
    right_cx: float

    def __post_init__(self):
        need(type(self.width) is int and type(self.height) is int and
             np.isfinite(self.right_cx), "lens")
        self.eye(0)

    @property
    def offset(self):
        return self.right_cx-self.cx

    def eye(self, i):
        need(i in (0, 1), "eye")
        return Rig(self.width, self.height, self.fx, self.fy, self.right_cx if i else self.cx,
                   self.cy, self.base)

    def project(self, xyz, i):
        return self.eye(i).project(xyz.astype(float)-[i*self.base, 0., 0.])

    def chart(self, xyz):
        return np.column_stack((self.project(xyz, 0), self.fx*self.base/xyz[:, 2].astype(float)))

    def cameras(self, gs):
        cams = []
        for i in (0, 1):
            x = i*self.base
            V, PV, tx, ty = render41.matrix(self.eye(i), x)
            cfg = gs.GaussianRasterizationSettings(
                image_height=self.height, image_width=self.width,
                tanfovx=float(tx), tanfovy=float(ty), bg=tensor([0., 0., 0.]),
                scale_modifier=1., viewmatrix=tensor(V.T), projmatrix=tensor(PV.T),
                sh_degree=0, campos=tensor([x, 0., 0.]), prefiltered=False,
                debug=False, antialiasing=False)
            cams.append(gs.GaussianRasterizer(raster_settings=cfg))
        return cams

    def inspect(self, state):
        n = validate(state)
        xyz = state["xyz"]
        z = xyz[:, 2]
        need(((z > .21) & (z < 120.)).all(), "near/far")
        for i in (0, 1):
            uv, k = self.project(xyz, i), self.eye(i)
            size = np.array([k.width, k.height])
            need(((uv >= 0) & (uv <= size-1)).all(), "viewport")
            need((np.abs(uv-[k.cx, k.cy]) <= .65*size).all(), "conic guard")
        eig = np.linalg.eigvalsh(covariance(state["quat"].astype(float),
                                           state["scale"].astype(float)))
        need(np.isfinite(eig).all() and eig.min() > 0, "SPD")
        return dict(kernels=n, z_m=[float(z.min()), float(z.max())],
                    eigen_m2=[float(eig.min()), float(eig.max())])


def providers(D):
    """左核心原始有限 D 为唯一源。返回每个位置的供者行优先索引，负值表示未答。"""
    ok = np.isfinite(D)
    need(D.ndim == 2 and ok.any() and not np.isinf(D).any() and (D[ok] > 0).all(), "D")
    ids = np.arange(D.size).reshape(D.shape)
    raw = np.where(ok, ids, -1)
    dist, ix = distance_transform_edt(~ok, return_indices=True)
    near = ids[tuple(ix)]
    # 每位有缺口的供者转移到分区内最远的一处，等距按行优先取首项。
    move = raw.copy().ravel()
    missing = ids[~ok]
    order = np.lexsort((missing, -dist[~ok], near[~ok]))
    donors, first = np.unique(near[~ok][order], return_index=True)
    move[donors] = -1
    move[missing[order[first]]] = donors
    # 同一行取左右最近的旧答，均有时取较远的物层；整行无答才用二维最近。
    left = np.maximum.accumulate(raw, axis=1)
    right = np.minimum.accumulate(np.where(ok, ids, D.size)[:, ::-1], axis=1)[:, ::-1]
    depth = np.r_[D.ravel(), np.inf]
    row = np.where(depth[left] <= depth[right], left, right)
    row = np.where((left < 0) & (right == D.size), near, row)
    need(np.array_equal(np.sort(move[move >= 0]), ids[ok]), "donor multiset")
    for source in (row, near):
        need(ok.ravel()[source].all() and (source[ok] == ids[ok]).all(), "source changed")
    return dict(sparse=raw, swap=move.reshape(D.shape), nearest=near, row=row)


def seed(k, core, D, gray8, source):
    """位置决定核 ID 与左眼灰度，供者只提供 D。外观初值用量化区间中点。"""
    x0, y0, x1, y1 = core
    need(source.shape == D.shape == (y1-y0, x1-x0) and
         gray8.shape == (k.height, k.width) and gray8.dtype == np.uint8, "seed grid")
    y, x = np.nonzero(source >= 0)
    ids = y*D.shape[1]+x
    d = D.ravel()[source[y, x]]
    need(np.isfinite(d).all() and (d > 0).all(), "invalid provider")
    u, v = x+x0, y+y0
    xyz = k.eye(0).inverse(np.column_stack([u, v]), d)
    n = len(d)
    state = dict(xyz=xyz, scale=xyz[:, 2:]*[.67/k.fx, .60/k.fy, .28/k.fx],
                 quat=np.tile([1., 0., 0., 0.], (n, 1)),
                 alpha=np.full(n, .65), gray=(gray8[v, u].astype(float)+.5)/256.,
                 id=ids.astype(np.int64), parent=np.full(n, -1, np.int64),
                 born=np.zeros(n, np.int64))
    k.inspect(state)
    return state


def observations(k, photo, mask):
    """先剔除无效值。每眼归一分母为固定像素数，黑色原图像素仍有效。"""
    need(photo.shape == mask.shape == (2, k.height, k.width) and mask.dtype == bool, "support")
    need(mask.any(axis=(1, 2)).all() and np.isfinite(photo[mask]).all() and
         (photo[mask] >= 0).all() and (photo[mask] <= 1).all(), "invalid photo")
    return tensor(np.where(mask, photo, 0.)), tensor(mask)


def splat(cam, x, s, q, a, color, screen=None):
    if screen is None:
        screen = torch.zeros_like(x)
    return cam(means3D=x, means2D=screen, opacities=a, colors_precomp=color.contiguous(),
               scales=s, rotations=q)


class Model:
    """固定拓扑，p=(u,v,D) 均为原生像素。不使用旧模型的视差和轴长截断。"""

    def __init__(self, k, state, native=None):
        k.inspect(state)
        self.k = k
        self.meta = {key: state[key].copy() for key in META}
        if native is None:
            need(all(((state[key] > 0) & (state[key] < 1)).all()
                     for key in ("gray", "alpha")), "logit interior required")
            params = [tensor(k.chart(state["xyz"])), tensor(state["quat"]),
                      tensor(state["scale"]).log(), torch.logit(tensor(state["alpha"][:, None])),
                      torch.logit(tensor(state["gray"][:, None]))]
        else:
            need(all(np.array_equal(native[t], state[t]) for t in META), "restart IDs")
            params = [tensor(native[t]) for t in PARAMS]
        self.params = params
        self.p, self.q, self.s, self.a, self.c = params
        for v, dim in zip(params, DIMS, strict=True):
            need(v.shape == (len(state["id"]), dim) and torch.isfinite(v).all(), "block")
            v.requires_grad_()
        self.opt = torch.optim.Adam([dict(params=[p], lr=r) for p, r in zip(params, RATES, strict=True)],
                                    eps=1.e-10, betas=(.9, .999), foreach=False, fused=True)
        if native is not None:
            check = self.export()
            need(all(np.array_equal(check[t], state[t]) for t in KEYS), "native restart drift")

    def xyz(self):
        u, v, d = self.p.unbind(1)
        z = self.k.fx*self.k.base/d
        return torch.stack(((u-self.k.cx)*z/self.k.fx, (v-self.k.cy)*z/self.k.fy, z), 1)

    def native(self):
        return dict(**{t: array(p) for t, p in zip(PARAMS, self.params, strict=True)}, **self.meta)

    @torch.no_grad()
    def export(self):
        out = dict(xyz=array(self.xyz()), quat=array(normalize(self.q, dim=1)),
                   scale=array(self.s.exp()), alpha=array(self.a.sigmoid().flatten()),
                   gray=array(self.c.sigmoid().flatten()), **self.meta)
        validate(out)
        return out

    def render(self, cam, measure=False, screen=None):
        xyz = self.xyz()
        g = self.c.sigmoid()
        col = torch.cat((g, torch.ones_like(g), xyz[:, 2:]), 1) if measure else g.expand(-1, 3)
        return splat(cam, xyz, self.s.exp(), normalize(self.q, dim=1), self.a.sigmoid(), col, screen)

    @torch.no_grad()
    def guard(self):
        k = self.k
        u, v, d = self.p.unbind(1)
        z = k.fx*k.base/d
        good = (z > .21) & (z < 120.) & (v >= 0) & (v <= k.height-1)
        good &= (v-k.cy).abs() <= .65*k.height
        for x, cx in ((u, k.cx), (u-d+k.offset, k.right_cx)):
            good &= (x >= 0) & (x <= k.width-1) & ((x-cx).abs() <= .65*k.width)
        good &= torch.isfinite(self.q).all(1) & (self.q.norm(dim=1) > .99)
        good &= (self.s.abs() < 30).all(1) & (self.c.abs() < 20).all(1) & (self.a.abs() < 20).all(1)
        need(bool(good.all()), "parameter guard")

    def step(self, cams, obs, mask):
        self.opt.zero_grad(set_to_none=True)
        stats = []
        # 眼间累积梯度，按眼释放前向缓存。两眼同一次 Adam。
        for i, cam in enumerate(cams):
            frame, *_ = self.render(cam)
            mse = ((frame[0]-obs[i]).square()*mask[i]).sum()/mask[i].sum()
            (.5*mse).backward()
            stats.append(mse.detach())
            del frame, mse, _
        with torch.no_grad():
            norms = [x.grad.norm() for x in self.params]
            stats.extend(norms)
            stats.append(self.p.grad[:, 2].norm())
            result = array(torch.stack(stats))
            need(np.isfinite(result).all(), "loss or gradient")
            self.opt.step()
            self.q.copy_(normalize(self.q, dim=1))
            self.guard()
        return result
