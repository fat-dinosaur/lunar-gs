"""Autograd check using only two pinned, public renderer definitions."""
import ast
import hashlib
from pathlib import Path
import subprocess
import types

import numpy as np
import torch

from response import kappa

PIN = "afeaaec205b59a64d27bdb63b2d9d66a6ad229be"
BASE = "05_算法代码/relief_update/relief_update.py"
CONTROL = "05_算法代码/identifiability/solver.py"
BLOBS = {BASE: "05a5a75e7dd404eb9c6610ec89a6b3e4b79511d1",
         CONTROL: "b31faec89eff97ee9e8c49b82cde21f1fbffd58e"}


def source(path):
    data = subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent),
                                    "show", "--no-textconv", PIN+":"+path])
    blob = hashlib.sha1(b"blob %d\0" % len(data)+data).hexdigest()
    if blob != BLOBS[path]:
        raise ValueError("unexpected public revision")
    return data.decode("utf-8-sig")


def extract(text, path, names, **env):
    nodes = [x for x in ast.parse(text).body if isinstance(x, (ast.FunctionDef, ast.ClassDef))
             and x.name in names]
    if [x.name for x in nodes] != names:
        raise ValueError("unexpected definitions")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec", dont_inherit=True), env)
    return types.SimpleNamespace(**{k: env[k] for k in names})


def model_suite():
    original = source(BASE)
    needle = "depth = -.5*z.flatten() + .5"
    if original.count(needle) != 1:
        raise ValueError("unknown phase syntax")
    for b in (.5, .125, .875, 1.5):
        code = original if b == .5 else original.replace(needle, f"depth = -.5*z.flatten() + {b}")
        classes = extract(code, BASE, ["_stencil", "_Splat"], torch=torch)
        if b == .5:
            control = extract(source(CONTROL), CONTROL, ["_Normalized"], torch=torch, old=classes)
            yield "normalized", 0., control._Normalized
        yield str(b), float(kappa(b % 1)), classes._Splat


def run():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    n, mid = 17, 8
    g, sigma, contrast = 1.5, .60, .25
    lam = .5/g
    slope = np.tan(np.deg2rad(20.))
    views = torch.tensor([[slope, 0.], [-slope, 0.]], dtype=torch.float64)
    active = torch.ones((n, n), dtype=torch.bool)
    a = 1./(1.+2.*np.exp(-.5/sigma**2))
    s = (1.-a)/2.

    def psi(v):
        return v/np.sqrt(1.+(v/.045)**2)

    out = {}
    for name, kap, constructor in model_suite():
        model = constructor(views, active, sigma)
        result = {}
        for period in (3, 2):
            h = torch.zeros((n, n), dtype=torch.float64, requires_grad=True)
            row = torch.arange(n)-mid
            c = (.5+contrast*((row % period) == 0).double())[:, None].expand(n, n)
            prediction, opacity, mass = model.render(h/g, c)
            weights = (opacity.detach()/.6).clamp(max=1.)

            def derivative(v):
                return torch.autograd.grad(v, h, retain_graph=True)[0].detach().numpy()

            def at_source(reference):
                err = prediction-reference
                cost = .045**2*(torch.sqrt(1.+(err/.045)**2)-1.)
                return float(derivative(.5*(weights*cost).sum())[mid, mid])

            grad = at_source(c)
            result[f"period_{period}"] = grad
            if period == 2:
                np.testing.assert_allclose(grad, 0., atol=1.e-14, rtol=0)
                continue
            theory = lam*kap*contrast*(a*(1-a)*psi(-2*s*contrast)+2*s*(1-s)*psi(s*contrast))
            result["formula_3"] = float(theory)
            result["self_render"] = at_source(prediction.detach())
            np.testing.assert_allclose([grad, result["self_render"]], [theory, 0.],
                                       atol=1.e-14, rtol=0)
            np.testing.assert_allclose(mass[:, mid, mid].detach(), 1., atol=1.e-14, rtol=0)
            np.testing.assert_allclose(prediction[:, mid, mid].detach(), .5+a*contrast,
                                       atol=1.e-14, rtol=0)
            # Pixel at centre, source one step down and right. Fully interior.
            analytic = -s*s*a*contrast*(lam*kap+np.array([-slope, slope])/(g*sigma**2))
            auto = [float(derivative(v)[mid+1, mid+1]) for v in prediction[:, mid, mid]]
            np.testing.assert_allclose(auto, analytic, atol=1.e-14, rtol=0)
            result.update(view_jacobian_per_m=auto, theory_per_m=analytic.tolist())
        out[name] = result
    if out["0.5"] != out["1.5"]:
        raise ArithmeticError("integer phase not invariant")
    return dict(revision=PIN, blobs=BLOBS, checks=out)
