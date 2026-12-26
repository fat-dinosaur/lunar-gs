"""Image-only E010 solutions. No scene labels or generator inputs accepted here."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path
import sys
from textwrap import dedent
from time import perf_counter
from types import FunctionType

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT
if (not (ROOT/"05_算法代码/anisotropic_control/scanline.py").is_file()
        and ROOT.parent.name == "worktrees" and ROOT.parent.parent.name == "local"):
    BASE = ROOT.parents[2]
ALG = BASE/"05_算法代码"
LOCK = json.loads((HERE/"sources.json").read_bytes())
METHODS = ("gs", "normalized", "inverse", "joint", "line")


def require(value, message):
    if not value:
        raise ValueError(message)


def checksum(raw):
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def verify():
    for name, expected in LOCK["sha256_lf"].items():
        require(checksum((BASE/name).read_bytes()) == expected, "changed solver "+name)


verify()
sys.path.insert(0, str(ALG))
try:
    from relief_update import relief_update as old
    from relief_inverse import relief_inverse as inv
    from anisotropic_control import scanline
finally:
    sys.path.pop(0)
for mod, path in ((old, "relief_update/relief_update.py"),
                  (inv, "relief_inverse/relief_inverse.py"),
                  (scanline, "anisotropic_control/scanline.py")):
    require(Path(mod.__file__).resolve() == (ALG/path).resolve(), "unexpected module "+path)


class _Normalized(old._Splat):
    def signal(self, z, color):
        idx, k = self.footprint(z)
        def deposit(values):
            output = z.new_zeros((2, z.numel()))
            return output.scatter_add_(1, idx.flatten(1), values.flatten(1)).view(2, self.n, self.n)
        mass = deposit(k)
        numerator = deposit(k*color.reshape(1, -1, 1))
        return numerator/mass.clamp_min(1.e-7), -torch.expm1(-mass), mass

    def render(self, z, color, observed=None):
        """Keep the legacy fixed masks and diagnostic opacity, replace only the fitted signal."""
        trial = self.signal(z, color)
        if observed is None:
            return trial
        base = super().render(z, color, observed)
        return (trial[0], *base[1:])


@lru_cache(maxsize=4)
def phase_model(intercept):
    """Shift only the coordinate of the optical bins. No height or camera translation."""
    if intercept == .5:
        return old._Splat
    require(intercept in (.125, .875, 1.5), "unregistered bin phase")
    source = dedent(inspect.getsource(old._Splat.render))
    needle = "depth = -.5*z.flatten() + .5"
    require(source.count(needle) == 1, "unexpected optical bins")
    namespace = {**old._Splat.render.__globals__, "phase_constant": intercept}
    code = source.replace(needle, "depth = -.5*z.flatten() + phase_constant")
    exec(compile(code, "<locked E010 layer phase>", "exec"), namespace)
    return type("_Phase", (_Normalized,), {"signal": namespace["render"]})


def _bind(fn, **private):
    """Use exactly the original optimizer body with a private typed renderer binding."""
    return FunctionType(fn.__code__, {**fn.__globals__, **private}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


@lru_cache(maxsize=5)
def changed_forward(model):
    fit = _bind(old._fit, _Splat=model)
    refine = _bind(old.refine, _fit=fit)
    refine.__kwdefaults__ = old.refine.__kwdefaults__.copy()
    return refine


def methods_for(slopes):
    s = np.asarray(slopes)
    require(s.shape == (2, 2) and np.isfinite(s).all(), "expected two constant camera slopes")
    return METHODS if (s[:, 1] == 0.).all() else METHODS[:-1]


def solve(images, init_m, slopes, spacing_m, *, method, offset_px=None, steps=40,
          layer_intercept=.5):
    """Return height_m, valid, fitted, gain, bias, seconds on complete, registered stereo.

    Inputs in column/row order. The projection is grid + slopes * height_m / spacing_m.
    No hidden offset, transformed scanline, supplied texture or truth-dependent support.
    """
    start = perf_counter()
    allowed = methods_for(slopes)
    require(method in allowed, "unknown method or nonhorizontal scanline")
    if offset_px is not None:
        offset = np.asarray(offset_px)
        require(offset.shape == (2, 2) and np.all(offset == 0.), "requires zero offsets")
    require(all(not np.ma.isMaskedArray(x) and np.isfinite(x).all()
                for x in (images, init_m, slopes)), "complete finite arrays required")
    args = (images, init_m, slopes, spacing_m)
    require(layer_intercept == .5 or method == "gs", "phase control only for gs")
    if method == "line":
        ans = scanline.refine(*args, method="line", steps=steps, device="cpu")
    elif method in ("inverse", "joint"):
        ans = inv.refine(*args, method="pair" if method == "inverse" else "joint",
                         kernel="cubic", steps=steps, device="cpu")
    else:
        renderer = _Normalized if method == "normalized" else phase_model(layer_intercept)
        fn = old.refine if renderer is old._Splat else changed_forward(renderer)
        ans = fn(*args, steps=steps, device="cpu")
    z = ans["residual_m"]
    require(np.isfinite(z).all() and np.max(abs(z-init_m)) <= 2.50001, "outside trust region")
    require(np.array_equal(ans["init_m"], init_m), "initialization changed")
    return dict(method=method, height_m=z, valid=ans["valid"], fitted=ans["fitted"],
                gain=ans["gain"], bias=ans["bias"], seconds=perf_counter()-start)
