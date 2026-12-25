"""Independent mathematical probes, using complete, non-random detector grids."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anisotropic_control.scanline import render, VARIANTS

S = np.array([[-.36, 0.], [.21, 0.]])


def probes():
    t = torch.arange(-16., 17., dtype=torch.float64)
    y, x = torch.meshgrid(t, t, indexing="ij")
    c = .46+.16*torch.sin(1.36*y)+.09*torch.cos(.74*y)
    color = c+.12*torch.sin(.9*x+.6*y)
    direction = torch.cos(.4*x+.3*y)*torch.sin(.9*y)
    plateau = x*0+.73
    warped = plateau+.78*torch.cos(.21*x-.37*y)
    hole = torch.where(x < 0, 22., -22.).double()
    weight = torch.stack((torch.sin(1.2*x-.54*y), torch.cos(.6*x+.35*y)))
    region = np.s_[:, 5:-5, 5:-5]
    rows = []
    for name, z in (("integer", x*0), ("fractional", plateau),
                    ("tilt", plateau+.17*x-.12*y), ("smooth", warped), ("gap", hole)):
        reference = render(z, color, S, method="legacy")[0]
        for method in VARIANTS:
            def project(h, a=c):
                return render(h, a, S, method=method)[0]

            tex, opacity, _ = render(z, color, S, method=method)
            h = z.clone().requires_grad_()
            null = project(h)
            old_null = project(plateau)
            vjp = torch.autograd.grad((null*weight).sum(), h)[0]
            _, tangent = torch.autograd.functional.jvp(project, z, direction)
            _, tex_dir = torch.autograd.functional.jvp(lambda a: project(a, color), z, direction)
            eps = 1.e-5
            fd = (project(z+eps*direction, color)-project(z-eps*direction, color))/(2*eps)
            def mx(data):
                return float(data.detach().abs().max())
            rows.append(dict(condition=name, method=method,
                        legacy_max=mx(tex[region]-reference[region]),
                        legacy_frame_max=mx(tex-reference),
                        null_max=mx(null[region]-old_null[region]),
                        null_frame_max=mx(null-old_null), null_vjp_max=mx(vjp),
                        null_jvp_max=mx(tangent), textured_jvp_max=mx(tex_dir[region]),
                        fd_max=mx((tex_dir-fd)[region]), empty=int((opacity < 1.e-7).sum())))
    return rows
