"""Independent analytic directional derivatives on a fixed compositing branch."""
import torch


def direction(d, mode="lift"):
    """One world-space velocity field and the corresponding material changes."""
    x = d["means3D"].detach()
    motion = torch.zeros_like(x)
    dc = torch.zeros_like(d["colors"])
    dcov = torch.zeros_like(d["covariance"])
    if mode == "lift":
        motion[:, 2] = d["speed"]
    elif mode in ("radial", "dilation"):
        # First-order motion at unit rate in log range, along each centre's own ray.
        motion = x-d["camera"]
        if mode == "dilation":
            dcov = 2.*d["covariance"].detach()
    elif mode == "material":
        dc[:] = d["speed"][:, None]
    else:
        raise ValueError(mode)
    return dict(means3D=motion, covariance=dcov, colors=dc)


def shift(d, v, amount):
    return {**d, **{k: d[k]+amount*delta for k, delta in v.items()}}


def ad(d, out, v):
    paths = tuple(d[k] for k in v)
    result = []
    for value in (out["C"][0], out["A"], out["N"][0]):
        gradients = torch.autograd.grad(value, paths, retain_graph=True, allow_unused=True)
        result.append(sum((g*dv).sum() for g, dv in zip(gradients, v.values(), strict=True)
                          if g is not None))
    return torch.stack(result)


def _logdet_rate(m, dm):
    # tr(M^-1 dM) for symmetric 2 by 2 matrices.
    det = m[:, 0, 0]*m[:, 1, 1]-m[:, 0, 1]**2
    delta = m[:, 1, 1]*dm[:, 0, 0]+m[:, 0, 0]*dm[:, 1, 1]-2*m[:, 0, 1]*dm[:, 0, 1]
    return delta/det


@torch.no_grad()
def analytic(d, out, v, *, w_eps=1.e-7):
    """Use the chain rule and an explicit back-of-list radiance; no torch gradients."""
    view = d["view"][:3, :3]
    cam = d["means3D"] @ view.T+d["view"][:3, 3]
    vel = v["means3D"] @ view.T
    f = d["focal"]
    depth, dz = cam[:, 2:3], vel[:, 2:3]
    den = depth+w_eps
    dmu = f*(vel[:, :2]-cam[:, :2]*(dz/den))/den
    slope_rate = (vel[:, :2]-cam[:, :2]*(dz/depth))/depth
    slope_rate = torch.where(out["tangent_clamped"], 0., slope_rate)
    jac = out["jac"]
    dj = -jac*(dz/depth)[:, :, None] - (slope_rate*f/depth)[:, :, None]*view[2]
    half = dj @ d["covariance"] @ jac.transpose(1, 2)
    change = half+half.transpose(1, 2)+jac @ v["covariance"] @ jac.transpose(1, 2)
    w = out["w"]
    dp = -(w*dmu).sum(1)
    ds = .5*(w[:, :, None]*change*w[:, None, :]).sum((1, 2))
    dg = torch.zeros_like(dp)
    if d["aa"]:
        dg = .5*(_logdet_rate(out["screen"], change)-_logdet_rate(out["M"], change))
        dg = torch.where(out["aa_floor"], 0., dg)

    ids = out["ids"]
    alpha = out["ordered_alpha"]
    before = out["before"]
    da = torch.where(out["capped"][ids], 0., alpha)
    weights = out["weights"]
    colors = d["colors"][ids, 0]
    downstream = before*(1.-alpha)
    suffix_T = out["T"]/downstream
    # The back of item i includes all later retained items and background.
    terms = torch.cat((weights*colors, (out["T"]*d["bg"][0]).reshape(1)))
    back = terms.flip(0).cumsum(0).flip(0)[1:]/downstream
    path = {}
    for name, rate in (("position", dp), ("shape", ds), ("aa", dg)):
        factor = before*da*rate[ids]
        direct = (factor*colors).sum()
        lost = -(factor*back).sum()
        path[name] = dict(direct=direct, transmission=lost, dC=direct+lost, dA=(factor*suffix_T).sum())
    color = (weights*v["colors"][ids, 0]).sum()
    dc = sum(p["dC"] for p in path.values()) + color
    da_total = sum(p["dA"] for p in path.values())
    dn = (dc+(d["bg"][0]-out["N"][0])*da_total)/out["A"]
    return torch.stack((dc, da_total, dn)), dict(**path, material=color)


def changed(a, b):
    """Discrete events. Do not silently treat an across-event secant as a derivative."""
    fields = ("ids", "near_ok", "visible", "radius", "start", "end", "tangent_clamped", "aa_floor",
              "present", "gate", "capped", "allowed", "active")
    return [key for key in fields if not torch.equal(a[key], b[key])]


def values(out):
    return torch.stack((out["C"][0], out["A"], out["N"][0]))


def adjacent_limits(d, out, v):
    """Exact affine centre-key interval for the specified linear displacement."""
    ids = out["ids"]
    depth = out["depth"].detach()[ids]
    slope = (v["means3D"] @ d["view"][2, :3])[ids]
    gap, speed = depth.diff(), slope.diff()
    movable = speed != 0.
    roots = -gap[movable]/speed[movable]
    return dict(persistent_ties=int(((gap == 0) & ~movable).sum()),
                instantaneous_ties=int(((gap == 0) & movable).sum()),
                lower=float(roots[roots < 0.].max()) if (roots < 0.).any() else None,
                upper=float(roots[roots > 0.].min()) if (roots > 0.).any() else None)
