"""R339 训练参考核。相机系 X、列轴旋转 R、正半轴 s（标准差），输入均为 torch 张量。

不生成屏幕权或重排。每批只传有效重叠块。一次 prepare 可供同一视角多个像素使用。
"""
from typing import NamedTuple

import torch


class Local(NamedTuple):
    uv: torch.Tensor        # N x 2
    z: torch.Tensor         # N
    b: torch.Tensor         # N x 2，m/px
    v: torch.Tensor         # N，m²


def prepare(X, R, s, intr, *, lam=0.0, check=True):
    """常规无斜切针孔，intr=(fx,fy,cx,cy)，lam 是几何条件的像素方差。"""
    if X.ndim != 2 or X.shape[-1] != 3 or s.shape != X.shape or R.shape != (len(X), 3, 3):
        raise ValueError("X,s 应为 N×3，R 为 N×3×3")
    if not len(X) or X.dtype not in (torch.float32, torch.float64):
        raise ValueError("需非空 float32 或 float64 几何")
    if s.dtype != X.dtype or R.dtype != X.dtype or not (0 <= lam < float("inf")):
        raise ValueError("几何精度须相同，lam 为非负有限常量")
    f, c = X.new_tensor(intr).reshape(2, 2)
    z = X[:, 2]
    if check:
        if not ((z > 0).all() and (s > 0).all() and (f > 0).all()):
            raise ValueError("需正深度、正半轴与正焦距")
        eye = torch.eye(3, device=R.device, dtype=R.dtype)
        if not torch.allclose(R.mT @ R, eye.expand_as(R), atol=2e-5, rtol=2e-5):
            raise ValueError("轴须正交归一")

    h = X / z[:, None]
    uv = h[:, :2]*f + c
    # 先除一份各轴共用的尺度。用两轴乘积代替求逆，不构造 Σ 或其逆。
    ref = s.detach().amax(-1)
    a = s / ref[:, None]
    pair = a.roll(1, -1)*a.roll(2, -1)
    M = pair[:, :, None]*R.mT
    t = (M @ h[:, :, None]).squeeze(2)
    D = t.square().sum(-1)
    normal = (t[:, :, None]*M).sum(1) / D[:, None]
    b = -z[:, None]*normal[:, :2]/f
    v = ref.square()*a.prod(-1).square()/D

    if lam:
        # 各向同性屏幕噪声。余子式和正项求和避免两个近等数相减。
        fp = f*(ref/z)[:, None]
        L = R*a[:, None, :]
        row = L[:, 2, :]
        A = fp[:, :, None]*(L[:, :2, :]-h[:, :2, None]*row[:, None, :])
        cov = ref[:, None]*(A*row[:, None, :]).sum(-1)
        area = fp.prod(-1).square()
        det0 = area*D
        det = det0 + lam*(A.square().sum((1, 2))+lam)
        b = (det0[:, None]*b + lam*cov)/det[:, None]
        cross = (fp.flip(-1).square()*M[:, :, :2].square().sum(1)).sum(-1)
        v = ref.square()*(area*a.prod(-1).square()
                          + lam*(cross + lam*row.square().sum(-1)))/det
    loc = Local(uv, z, b, v)
    if check and (not all(torch.isfinite(x).all() for x in loc) or not (v > 0).all()):
        raise ArithmeticError("正定条件量失效，请检查坐标、轴比和计算精度")
    return loc


def at(loc, pixels, *, inverse=False):
    """P×2 像素。返回 (P×N 均值, N 个方差)。逆深是切线量。"""
    uv, z, b, v = loc
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not pixels.shape[0]:
        raise ValueError("需非空 P×2 像素")
    shift = ((pixels[:, None, :]-uv)*b).sum(-1)
    if inverse:
        return (1-shift/z)/z, (v/z.square())/z.square()
    return z+shift, v


def mixture(m, v, weights, *, freeze=True, check=True):
    """权是 P×N 前景贡献，不含背景。返回 均值、核内项、核间项，未合并尺度。"""
    if m.shape != weights.shape or v.shape != m.shape[1:] or m.ndim != 2:
        raise ValueError("条件参数或权重形状不符")
    w = weights.detach() if freeze else weights
    mass = w.sum(-1, keepdim=True)
    if check:
        if not ((w >= 0).all() and (mass > 0).all() and torch.isfinite(mass).all()):
            raise ValueError("无覆盖、负权或无效贡献，需显式处理")
        if not (torch.isfinite(m).all() and torch.isfinite(v).all() and (v >= 0).all()):
            raise ValueError("无效条件量")
        if ((w > 0) & (m <= 0)).any():
            raise ValueError("有效贡献中存在非正深度或非正逆深，需报告并检查视域")
    p = w/mass
    pivot = m.detach().gather(1, w.argmax(1, keepdim=True))
    diff = m-pivot
    shift = (p*diff).sum(1, keepdim=True)
    return ((pivot+shift).squeeze(1), (p*v).sum(1),
            (p*(diff-shift).square()).sum(1))


def features(loc, origin, anchor, *, inverse=False):
    """固定屏幕原点 o 与固定深度锚 a。返回 N×11 几何特征，交给同权线性累积。"""
    uv, z, b, v = loc
    intercept, var = at(loc, uv.new_tensor(origin).reshape(1, 2), inverse=inverse)
    c = intercept[0]-anchor
    slopes = -b/z[:, None].square() if inverse else b
    x, y = slopes.unbind(1)
    return torch.stack((torch.ones_like(z), c, x, y, var,
                        c*c, 2*c*x, 2*c*y, x*x, 2*x*y, y*y), 1)


def unpack(sums, pixels, origin, anchor):
    """P×11 的前景特征累积，须先筛支持。含差平方相减，故另交叉核对直接版。"""
    if sums.shape != (len(pixels), 11) or pixels.shape[1:] != (2,):
        raise ValueError("预期 P×11 累积及 P×2 像素")
    if not (torch.isfinite(sums).all() and (sums[:, 0] > 0).all()):
        raise ValueError("累积非有限或空覆盖")
    x, y = (pixels-pixels.new_tensor(origin)).unbind(1)
    c, dx, dy, var, a, b, d, xx, xy, yy = (sums[:, 1:]/sums[:, :1]).unbind(1)
    mean = c+x*dx+y*dy
    second = a+x*(b+x*xx+y*xy)+y*(d+y*yy)
    return mean+anchor, var, second-mean.square()


def short_plane(X, R, s, intr, pixels, *, ratio_limit, offset_floor):
    """有限厚面基线。按唯一最短轴定法向，无厚度项。两道门限须由调用方固定。"""
    if not (0 < ratio_limit < 1 and 0 <= offset_floor < float("inf")):
        raise ValueError("轴比门限须严格位于 (0,1)，偏移下限为非负长度")
    if X.ndim != 2 or X.shape[-1] != 3 or s.shape != X.shape or R.shape != (len(X), 3, 3):
        raise ValueError("X,s 应为 N×3，R 为 N×3×3")
    if not len(X) or not ((s > 0).all() and (X[:, 2] > 0).all()):
        raise ValueError("需非空、正深度、正轴")
    if not torch.allclose(R.mT @ R, torch.eye(3, device=R.device, dtype=R.dtype).expand_as(R),
                          atol=2e-5, rtol=2e-5):
        raise ValueError("轴须正交归一")
    f, c = X.new_tensor(intr).reshape(2, 2)
    v, ix = s.detach().sort(dim=1)
    if not ((v[:, 0] <= ratio_limit*v[:, 1]).all() and (f > 0).all()
            and torch.isfinite(s).all()):
        raise ValueError("最短轴不明确或内参、半轴无效")
    n = R.gather(2, ix[:, None, :1].expand(-1, 3, -1)).squeeze(-1)
    offset = (n*X).sum(1)
    if not (offset.abs() > offset_floor).all():
        raise ValueError("平面距相机中心过近")
    q = (((pixels-c)/f) @ n[:, :2].mT + n[:, 2])/offset
    if not (torch.isfinite(q).all() and (q > 0).all()):
        raise ValueError("该像素块含非正或无效交点")
    return q
