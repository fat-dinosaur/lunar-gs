"""R410 双眼累计转角预算。相同中心和尺度下，抑制旋转单独造成的投影扩张。"""
import numpy as np
import torch
from torch.nn.functional import normalize
from scipy.spatial.transform import Rotation

ETA = .5


def radii(k, state, q=None):
    """双眼最大投影标准差，px。不是 DGR 整数包围半径。"""
    x = state["xyz"].astype(float)
    quaternion = state["quat"] if q is None else q
    R = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_matrix()
    axes = R*state["scale"][:, None, :]
    result = []
    for i in (0, 1):
        xy = (x[:, :2]-[i*k.base, 0.])/x[:, 2:]
        A = (axes[:, :2]-xy[:, :, None]*axes[:, 2:])*np.array([k.fx, k.fy])[None, :, None]/x[:, 2:, None]
        S = A@A.swapaxes(1, 2)+.30*np.eye(2)
        result.append(np.sqrt(np.linalg.eigvalsh(S)[:, 1]))
    return np.stack(result, 1)


def angles(q, q0):
    a, b = [x.astype(float)/np.linalg.norm(x.astype(float), axis=1, keepdims=True) for x in (q, q0)]
    a = np.where((a*b).sum(1, keepdims=True) < 0., -a, a)
    return 4*np.arctan2(np.linalg.norm(a-b, axis=1), np.linalg.norm(a+b, axis=1))*180/np.pi


@torch.no_grad()
def limit(q, reference, xyz, scale, r0, k):
    """Shortest quaternion arc relative to the initial orientation, after Adam."""
    z = xyz[:, 2].double()
    x, y = xyz[:, 0].double(), xyz[:, 1].double()
    major = scale.double().amax(1)
    lengths = []
    for i in (0, 1):
        lengths.append(max(k.fx, k.fy)*major/z*torch.sqrt(1+((x-i*k.base)/z)**2+(y/z)**2))
    L = torch.stack(lengths, 1)
    cap = (ETA*r0/(2*L)).amin(1, keepdim=True).clamp(max=1.)
    u = normalize(q.double(), dim=1)
    base = normalize(reference.double(), dim=1)
    dot = (u*base).sum(1, keepdim=True)
    diff = torch.where(dot < 0, -u, u)-dot.abs()*base
    sine = diff.norm(dim=1, keepdim=True)
    changed = sine > cap
    stop = base*torch.sqrt((1-cap.square()).clamp_min(0))+cap*normalize(diff, dim=1)
    q.copy_(torch.where(changed, stop.to(q.dtype), q))
    return changed.flatten()


class Control:
    def __init__(self, model, state, arm):
        if arm not in ("base", "freeze", "limit"):
            raise ValueError("arm")
        self.arm = arm
        self.m = model
        self.q0 = model.q.detach().clone()
        self.hits = torch.zeros(len(self.q0), device=self.q0.device, dtype=torch.int32)
        self.r0 = torch.as_tensor(radii(model.k, state), device=self.q0.device)

    @torch.no_grad()
    def apply(self):
        m = self.m
        if self.arm == "freeze":
            m.q.copy_(self.q0)
        elif self.arm == "limit":
            self.hits += limit(m.q, self.q0, m.xyz(), m.s.exp(), self.r0, m.k)
            m.guard()
