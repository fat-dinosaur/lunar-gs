"""Secondary diagnostics. No monkeypatches or source rewrites."""
from stimuli import PITCH, PRIMARY, geometry, grid, np, region


def average(model, z, gray):
    pix, k = model.footprint(z)
    n = z.numel()
    def deposit(value):
        return z.new_zeros((2, n)).scatter_add_(1, pix.flatten(1), value.flatten(1))
    return (deposit(k*gray.reshape(1, n, 1))/deposit(k).clamp_min(1.e-7)).view(2, *z.shape)


def secondary(mod, imgs, slopes, control, factor):
    """Zero initial surface, no missing data, fixed priors, exactly 40 steps.

    Keep the original kernels and support. Reassemble loss and updates locally
    so the height step can be varied independently of appearance.
    """
    t = mod.torch
    if not np.isfinite(imgs).all():
        raise ValueError("secondary control only for complete arrays")
    n = imgs.shape[-1]
    initial = mod.refine(imgs, np.zeros_like(imgs[0]), slopes, PITCH, steps=0)
    good = t.from_numpy(initial["valid"])
    support = t.ones_like(good)
    motion = t.tensor(slopes, dtype=t.float32)
    model = mod._Splat(motion, support, .6)
    obs = t.tensor(imgs, dtype=t.float32)
    z = t.zeros((n, n))
    sampled, counts = mod._sample(obs, t.isfinite(obs), model.project(z))
    gain = t.from_numpy(initial["gain"]).view(2, 1, 1)
    bias = t.from_numpy(initial["bias"]).view(2, 1, 1)
    target = obs*gain+bias
    gray = (((sampled*gain+bias)*counts).sum(0)/counts.sum(0)).clamp(-.5, 1.5)
    weight = (t.from_numpy(initial["opacity"])/.6).clamp(max=1.)
    q, lap = mod._solve_axis(n)
    contrast = sum(v.diff(dim=i).square().mean() for v in target for i in (0, 1))/4
    sens = max(.001, float(contrast))*float(motion.double().square().sum(-1).mean())
    h_op = (max(.0001, 1.8*sens)+.00020+.00065*lap.square()).reciprocal()
    c_op = ((-.36*lap).exp()+.025*lap+.06).reciprocal()

    def apply_operator(arr, filt):
        return q.T @ ((q @ arr @ q.T)*filt) @ q

    z.requires_grad_()
    gray.requires_grad_()
    vh, vc = t.zeros_like(z), t.zeros_like(gray)
    for _ in range(40):
        pred = average(model, z, gray) if control == "mass" else model.render(z, gray)[0]
        r = (pred-target)/.045
        loss = .0001*z.square().sum()+.00065*mod._bend(z, support)
        loss = loss+.5*(weight*(.045**2*((1+r.square()).sqrt()-1))).sum()
        loss = loss+.0125*sum(gray.diff(dim=d).square().sum() for d in (0, 1))
        hz, cg = t.autograd.grad(loss, (z, gray))
        with t.no_grad():
            vh.mul_(.62).add_(apply_operator(hz*good, h_op), alpha=-.42*factor)
            vc.mul_(.30).add_(apply_operator(cg, c_op), alpha=-.68)
            z.copy_((z+vh.clamp(-.30, .30)).clamp(-2.5/PITCH, 2.5/PITCH)*good)
            gray.add_(vc.clamp(-.12, .12)).clamp_(-.5, 1.5)
    with t.no_grad():
        _, _, _, cover, vis = model.render(z, gray, t.isfinite(obs))
    usable = good & (cover.amin(0) >= .9) & (vis.amin(0) >= .18)
    return dict(residual_m=z.detach().double().numpy()*PITCH, valid=initial["valid"],
                usable=usable.numpy(), gain=initial["gain"])


def probe(mod, spec, imgs, slopes, vectors):
    """Derivative for h=a cos(2*theta1). Split half-sum and half-difference."""
    t = mod.torch
    _, normal, _ = geometry(spec, vectors)
    n = spec["n"]
    u = grid(n)@normal
    v = t.from_numpy(np.cos(2*(2*np.pi*u/6.5+PRIMARY[spec["phase"], 0])))
    color = t.from_numpy(imgs[0])
    truth = t.from_numpy(imgs)
    mask = t.ones_like(color, dtype=t.bool)
    for name in ("forward", "depth_only", "mass"):
        s = slopes if name != "depth_only" else np.zeros_like(slopes)
        model = mod._Splat(t.from_numpy(s), mask, .6)

        def render(a):
            z = v*(a/PITCH)
            return average(model, z, color) if name == "mass" else model.render(z, color)[0]

        for eps in (.001, .0001):
            plus, minus = render(eps), render(-eps)
            deriv = region((plus-minus)/(2*eps))
            common = deriv.mean(0)
            opposite = (deriv[1]-deriv[0])*.5
            dl = (region(plus-truth).square().mean()-region(minus-truth).square().mean())/(4*eps)
            yield dict(axis=spec["axis"], phase=spec["phase"], mode=name, eps_m=eps,
                       rms_shared_per_m=common.square().mean().sqrt().item(),
                       rms_opposite_per_m=opposite.square().mean().sqrt().item(),
                       derivative_half_mse_per_m=dl.item())
