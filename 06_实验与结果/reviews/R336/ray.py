"""R336 双精度 CPU 射线原语。无排序，无颜色合成。长度均用同一单位。

每条射线与每个椭球成对，空间 O(BN)。R 的列为世界中的局部主轴。
传入的 axes 是高斯标准差，等值壳半轴为 level * axes。
"""
from dataclasses import dataclass
from enum import IntEnum
import math

import torch
from torch import Tensor


class State(IntEnum):
    MISS = 0       # 整条直线未穿壳
    PAST = 1       # 出口不晚于近截面，或切点严格在其后方
    TOUCH = 2      # 近截面上或更远的孤立相切
    CUT = 3        # 近截点在严格内部
    FRONT = 4      # 保留横穿的入口，含入口恰在近截点


@dataclass(frozen=True)
class RayBatch:
    state: Tensor
    boundary: Tensor     # 非光滑或接近切换面，几何分支停止反传
    train_front: Tensor
    entry: Tensor        # 仅 FRONT，否则 0
    point: Tensor        # 同上，最后一维为世界坐标
    normal: Tensor       # 同上，世界外法向
    exit: Tensor         # 仅 FRONT 或 CUT，否则 0
    peak: Tensor         # 整条直线上的峰值位置，按有向弧长计
    radius2: Tensor      # 直线的最小马氏距离平方
    length: Tensor       # [near, ∞) 原核积分，保留无限尾
    tau: Tensor          # 无量纲光学深度
    opacity: Tensor      # 1 - exp(-tau)
    transmission: Tensor
    total_transmission: Tensor   # [B]


def _check(x, shape):
    if (not isinstance(x, Tensor) or x.device.type != 'cpu' or x.dtype != torch.float64
            or x.shape != shape or not torch.isfinite(x).all()):
        raise ValueError(f'需要有限 CPU float64 张量 {shape}')


def _positive(x):
    # 不在此处 abs 或补 ε，避免把坏轴当成合法训练样本。
    if (x <= 0).any():
        raise ValueError('长度和方向范数须严格为正')


def _finite(*args):
    if any(not torch.isfinite(x).all() for x in args):
        raise FloatingPointError('中间量越界，请平移局部原点或改变数值尺度')


def _unit(x):
    # 先缩放避免直接平方溢出。缩放因子会在归一化中消去。
    magnitude = x.detach().abs().amax(-1, keepdim=True)
    _positive(magnitude)
    if (magnitude < torch.finfo(x.dtype).tiny).any():
        raise FloatingPointError('方向为次正规数，导数可能溢出')
    scaled = x / magnitude
    return scaled / torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)


def extinction_from_alpha(axes: Tensor, alpha: Tensor) -> Tensor:
    """把局部等方向余弦、过中心全直线的不透明度转换成峰值消光，单位 1/长度。"""
    n = len(axes)
    _check(axes, (n, 3))
    _check(alpha, (n,))
    _positive(axes)
    if ((alpha < 0) | (alpha >= 1)).any():
        raise ValueError('参考不透明度必须在 [0,1)')
    inv_length = torch.linalg.vector_norm(1 / axes, dim=1) / math.sqrt(6*math.pi)
    result = -torch.log1p(-alpha) * inv_length
    _finite(inv_length, result)
    _positive(inv_length)
    return result


def _output(value, valid, boundary):
    """保留边界的前向读数。无效项在计算图中使用有限占位。"""
    if value.ndim == 3:
        valid, boundary = valid[..., None], boundary[..., None]
    return torch.where(valid, torch.where(boundary, value.detach(), value), 0.)


def cast(origin: Tensor, direction: Tensor, center: Tensor, rotation: Tensor,
         axes: Tensor, extinction: Tensor, *, near=0., level=2.,
         guard=1.e-6) -> RayBatch:
    """输入 [B,3]、[B,3]、[N,3]、[N,3,3]、[N,3]、[N]。

    near 为实际弧长标量或 [B]。level 和 guard 为固定无量纲数。
    guard 只冻结靠近切点或近截换支的表面导数，不改变光学项。
    """
    b, n = len(origin), len(center)
    for data, shape in [(origin, (b, 3)), (direction, (b, 3)), (center, (n, 3)),
                        (rotation, (n, 3, 3)), (axes, (n, 3)), (extinction, (n,))]:
        _check(data, shape)
    _positive(axes)
    if (extinction < 0).any():
        raise ValueError('消光系数不能为负')
    if (not math.isfinite(level) or level <= 0 or not math.isfinite(guard)
            or guard < 0):
        raise ValueError('等值半径须为正，边界带须非负')
    if not isinstance(near, Tensor):
        near = origin.new_tensor(near)
    _check(near, () if near.ndim == 0 else (b,))
    if (near < 0).any():
        raise ValueError('近截距离不能为负')
    near = near.expand(b)[:, None]
    r = rotation.detach()
    if (not torch.allclose(r.mT @ r, torch.eye(3, dtype=r.dtype).expand_as(r),
                           atol=1.e-10, rtol=0.) or (torch.linalg.det(r) <= 0).any()):
        raise ValueError('需要局部到世界的正旋转')

    # 从近截点起算。用单位白化方向 j 直接分解局部位置 z = p j + foot。
    u = _unit(direction)
    offset = origin[:, None] - center + near[..., None] * u[:, None]
    def local(a):
        return (a.unsqueeze(-2) @ rotation).squeeze(-2) / axes
    z, velocity = local(offset), local(u[:, None])
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    _finite(z, speed)
    _positive(speed)
    j = velocity / speed[..., None]
    p = (z*j).sum(-1)
    foot = z - p[..., None]*j
    m2 = foot.square().sum(-1)
    peak = near - p/speed
    disc = level**2 - m2
    _finite(m2, peak, disc)

    # 切点单列。先替换非正被开方数，避免反向传播碰到 sqrt(0)。
    through = disc > 0
    root = torch.sqrt(torch.where(through, disc, 1.))
    front = through & (p <= -root)
    cut = through & (p > -root) & (p < root)
    touch = (disc == 0) & (p <= 0)
    state = torch.full_like(p, int(State.PAST), dtype=torch.int64)
    for mask, kind in [(disc < 0, State.MISS), (front, State.FRONT),
                       (cut, State.CUT), (touch, State.TOUCH)]:
        state = torch.where(mask, int(kind), state)

    # 近切用判别余量，近截换支用白化距离。数值带是诊断，不是误差证明。
    rounding = 64 * torch.finfo(z.dtype).eps * (1+level+z.detach().abs().amax(-1))
    grazing = disc.abs() <= guard + (1+2*level)*rounding
    endpoint = through & ((p.abs()-root).abs() <= guard + rounding)
    boundary = grazing | endpoint
    arrival = near + (-p-root)/speed
    departure = near + (-p+root)/speed
    point = origin[:, None] + arrival[..., None]*u[:, None]
    q = torch.where(front[..., None], foot-root[..., None]*j, j)
    normal = _unit((rotation @ (q/axes).unsqueeze(-1)).squeeze(-1))
    _finite(point, departure, normal)

    # 弧长积分原语与等值壳分离。erfc 直接计算小尾概率，弱消光用 expm1。
    length = math.sqrt(math.pi/2)*torch.exp(-.5*m2)*torch.erfc(p/math.sqrt(2))/speed
    tau = extinction * length
    total = tau.sum(1)
    _finite(length, total)
    return RayBatch(state, boundary, front & ~boundary,
                    _output(arrival, front, boundary), _output(point, front, boundary),
                    _output(normal, front, boundary), _output(departure, front | cut, boundary),
                    peak, m2, length, tau, -torch.expm1(-tau), torch.exp(-tau), torch.exp(-total))
