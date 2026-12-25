"""Metric grid fitting. No scene IDs, targets or ray truth in the interface."""
from numbers import Integral

import numpy as np
import torch
from relief_update import relief_update as old
from relief_inverse import relief_inverse as inv
from .project import geometry, operator, LIMIT, METHODS


def _fit(data, init, slopes, gsd, steps, method):
    n = len(init)
    geometry(slopes, n, gsd)
    args = data, init, slopes, gsd
    if method == "inverse":
        config = dict(method="pair", kernel="sinc", max_abs_m=LIMIT)
        initial = inv.refine(*args, steps=0, **config)
        pair = inv.refine(*args, steps=steps, **config)
        def cost(pred):
            r = pred["warped"]
            keep = pred["matched"]
            w = pred["inverse_weight"].mean(0)[keep]
            v = .5*(r[0]-r[1])[keep]
            return float((inv._rho(torch.from_numpy(v)).numpy()*w).sum()/max(w.sum(), 1.e-8))
        return dict(residual_m=pair["residual_m"], init_m=pair["init_m"], delta_m=pair["delta_m"],
                    valid=pair["valid"], supported=pair["matched"], gain=pair["gain"], bias=pair["bias"],
                    cost_start=cost(initial), cost_end=cost(pair), warped=pair["warped"])

    base = old.refine(*args, steps=0, max_abs_m=LIMIT)
    active = torch.from_numpy(base["valid"])
    have = torch.ones_like(active)
    observed = torch.ones((2, n, n), dtype=torch.bool)
    z0 = torch.tensor(init/gsd, dtype=torch.float32)
    frames = torch.tensor(data, dtype=torch.float32)
    s = torch.tensor(slopes, dtype=torch.float32)
    op = operator(method, slopes, n, gsd, torch.float32)
    coords = old._Splat(s, have, .60).project(z0)
    sample, ok = old._sample(frames, observed, coords)
    gain = torch.from_numpy(base["gain"])[:, None, None]
    bias = torch.from_numpy(base["bias"])[:, None, None]
    target = frames*gain+bias
    gray = ((sample*gain+bias)*ok).sum(0)/ok.sum(0).clamp_min(1.e-6)
    gray[ok.sum(0) == 0] = .5
    gray.clamp_(-.5, 1.5).requires_grad_()
    z = z0.clone().requires_grad_()
    rays = (torch.from_numpy(base["opacity"])/.6).clamp(max=1.)

    def photo(frame):
        return .5*(rays*inv._rho(frame-target)).sum()

    with torch.no_grad():
        norm = .5*rays.sum().clamp_min(1.e-8)
        start = photo(op(z*gsd, gray)[0])/norm
    if steps and active.any():
        q, lap = old._solve_axis(n)
        contrast = sum((v.diff(dim=i).square().mean() for v in target for i in (0, 1)))/4
        sensitivity = max(.001, float(contrast))*float(s.double().square().sum(-1).mean())
        scale = max(.0001, 1.8*sensitivity)
        inv_z = (scale+.00020+.00065*lap.square()).reciprocal()
        inv_gray = ((-.36*lap).exp()+.025*lap+.06).reciprocal()
        def solve(v, filt):
            return q.T @ ((q @ v @ q.T)*filt) @ q
        vz, vg = torch.zeros_like(z), torch.zeros_like(gray)
        for _ in range(steps):
            z.grad = gray.grad = None
            loss = .00020*.5*(z-z0).square().sum()+.00065*old._bend(z, have)
            loss = loss+photo(op(z*gsd, gray)[0])
            loss = loss+.5*.025*sum(gray.diff(dim=d).square().sum() for d in (0, 1))
            loss.backward()
            with torch.no_grad():
                vg.mul_(.30).add_(solve(gray.grad, inv_gray), alpha=-.68)
                gray.add_(vg.clamp(-.12, .12)).clamp_(-.5, 1.5)
                vz.mul_(.62).add_(solve(z.grad*active, inv_z), alpha=-.42)
                shift = (z-z0+vz.clamp(-.30, .30)).clamp(-2.5/gsd, 2.5/gsd)
                z.copy_((z0+shift*active).clamp(-LIMIT/gsd, LIMIT/gsd))

    with torch.no_grad():
        signal, gap = op(z*gsd, gray)
        delta = (z-z0).numpy().astype(float)*gsd
        delta[~base["valid"]] = 0.
        h = (init+delta).clip(-LIMIT, LIMIT)
        if not np.isfinite(h).all() or not torch.isfinite(signal).all():
            raise ArithmeticError("nonfinite fit")
        return dict(residual_m=h, init_m=base["init_m"], delta_m=h-init, valid=base["valid"],
                    supported=base["valid"].copy(), gain=base["gain"], bias=base["bias"],
                    cost_start=float(start), cost_end=float(photo(signal)/norm),
                    fitted=((signal-bias)/gain).numpy(), gap=gap.numpy(), gray=gray.numpy())


def refine(images, residual_init_m, slopes, gsd_m=2., *, steps=20, method="direct", device="cpu"):
    """Complete [2,N,N] images, [N,N] metric heights, [2,2] E/S slopes."""
    if (method not in METHODS or not isinstance(steps, Integral) or isinstance(steps, bool)
            or steps < 0 or str(device) != "cpu"):
        raise ValueError("expected supported method, integer steps and CPU")
    im = old._array(images, "images")
    z = old._array(residual_init_m, "residual_init_m")
    s = old._array(slopes, "slopes")
    if (z.ndim != 2 or z.shape[0] != z.shape[1] or im.shape != (2, *z.shape)
            or not np.isfinite(im).all() or not np.isfinite(z).all()):
        raise ValueError("complete square stereo tiles required")
    threads = torch.get_num_threads()
    try:
        if threads != 1:
            torch.set_num_threads(1)
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cpu", enabled=False):
            return _fit(im, z, s, gsd_m, int(steps), method)
    finally:
        if threads != 1:
            torch.set_num_threads(threads)
