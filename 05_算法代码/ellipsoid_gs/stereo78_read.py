"""R387 独立重读。直接用持久化的米制 xyz、正轴和旋转，不建优化器。"""
import numpy as np
import torch

if __package__:
    from .field import read
    from .stereo78 import tensor, need, array
else:
    from field import read
    from stereo78 import tensor, need, array


def unpack(packed):
    need(packed.ndim == 3 and packed.shape[0] == 3 and bool(torch.isfinite(packed).all()),
         "invalid packed read")
    gray, alpha, az = packed.detach().unbind(0)
    z = torch.where(alpha > 1.e-6, az/alpha.clamp_min(1.e-6), torch.zeros_like(alpha))
    return dict(image=array(gray), alpha=array(alpha), z=array(z))


def direct(state, cam, support):
    """颜色雅可比的列和等于该核在选定像素上的实际前缀贡献。"""
    xyz = tensor(state["xyz"])
    colors = torch.stack((tensor(state["gray"]), torch.ones_like(xyz[:, 2]), xyz[:, 2]), 1)
    colors.requires_grad_()
    out, radius, *_ = cam(means3D=xyz, means2D=torch.zeros_like(xyz),
                          opacities=tensor(state["alpha"][:, None]),
                          colors_precomp=colors, scales=tensor(state["scale"]),
                          rotations=tensor(state["quat"]))
    mass = torch.autograd.grad((out[0]*support).sum(), colors)[0][:, 0]
    v = unpack(out)
    v.update(mass=array(mass), radius=array(radius))
    need(all(np.isfinite(a).all() for a in v.values()) and
         (v["mass"] >= 0).all() and (v["alpha"] >= 0).all() and
         (v["alpha"] <= 1.00001).all(), "invalid read")
    a = float((v["alpha"]*array(support)).sum(dtype=float))
    b = float(v["mass"].sum(dtype=float))
    need(abs(a-b) <= 1.e-5*max(a, 1.), "opacity accounting")
    return v, abs(a-b)/max(a, 1.)


def reload_pair(path, k, cams, support):
    state = read(path)
    geometry = k.inspect(state)
    checks = [direct(state, cam, support[i]) for i, cam in enumerate(cams)]
    pair = [v for v, gap in checks]
    info = dict(**geometry, mass_relative=[gap for v, gap in checks])
    return state, pair, info


def witness(a, b):
    """同一像素轴读出，另报覆盖变化和共同命中处轴深。"""
    shape = a["z"].shape
    need(len(shape) == 2 and all(v[key].shape == shape and np.isfinite(v[key]).all()
                                  for v in (a, b) for key in ("image", "alpha", "z")),
         "incompatible read")
    both = (a["z"] > 0) & (b["z"] > 0)
    need(both.any(), "no common hit")
    gap = lambda key: float(abs(a[key]-b[key]).max(initial=0.))
    return dict(max_gray=gap("image"), max_alpha=gap("alpha"),
                common=int(both.sum()), lost=int(((a["z"] > 0) & (b["z"] == 0)).sum()),
                gained=int(((b["z"] > 0) & (a["z"] == 0)).sum()),
                max_z_mm=float(abs(a["z"][both]-b["z"][both]).max(initial=0.))*1000.)
