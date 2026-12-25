"""Single-sheet diagnostic alternatives. The required row topology is known by construction."""
import math
import torch
from ordered import render, scene


def foreground(d, out, *, area=False, separate_rows=False):
    """Estimate opaque radiance, not opacity. Reuses the culled footprint before sorting."""
    weight = out["alpha"]
    if area:
        # Horizontal quadrature cell projected into the detector; normalize each Gaussian's mass.
        projected = d["focal"]**2*(d["H"]-d["means3D"][:, 2])/out["depth"]**3
        weight = weight*projected/torch.sqrt(out["det"])
    groups = 2 if separate_rows else 1
    weight = weight.reshape(groups, -1)
    colors = d["colors"][:, 0].reshape(groups, -1)
    # Fixed y interpolation is only for the centre slit, y=0, between +/-0.5.
    return ((weight*colors).sum(dim=1)/weight.sum(dim=1)).mean()


def project_slit(x, h, s=.75, distance=30.):
    """Continuous ideal camera on the y=0 slit. No 1e-7 homogenous regularizer."""
    f = distance*(1+s*s)
    return f*(x+s*h)/(f+s*x-h)


def cells(d):
    """Piecewise-constant projected cell integration for a single regular surface.

    Two registered material lanes. Their midline is horizontal; cells do not fold.
    The aperture is [-.5,.5]. This is a restricted geometric comparator.
    """
    xyz = d["means3D"].reshape(2, -1, 3)
    h = xyz[:, 0, 2].mean()
    x = xyz[0, :, 0]
    bounds = torch.cat((x[:1]-.25, .5*(x[1:]+x[:-1]), x[-1:]+.25))
    p = project_slit(bounds, h, d["s"], d["H"])
    if not bool(torch.all(p.diff() > 0.) and p[0] < -.5 and p[-1] > .5):
        raise ValueError("folded or incomplete row")
    width = p.clamp(-.5, .5).diff()
    midline = d["colors"][:, 0].reshape(2, -1).mean(dim=0)
    return (midline*width).sum()


def physical(amount, pattern):
    """Known continuous reference integrated over the exact slit aperture."""
    h = (.37+amount)*.5
    if pattern == "plain":
        return .55 + 0.*h
    if pattern == "edge":
        return .55 + .1*(.5-project_slit(0., h).clamp(-.5, .5))
    if pattern == "stripe":
        bounds = h.new_tensor([.31, .43])
        return .55 + .1*project_slit(bounds, h).clamp(-.5, .5).diff()[0]
    raise ValueError(pattern)


def model(amount, pattern, phase):
    data = scene(delta=amount, phase=phase)
    x = data["means3D"][:, 0]
    if pattern == "edge":
        data["colors"] = data["colors"] + .1*(x > 0.)[:, None].to(x)
    if pattern == "stripe":
        data["colors"] = data["colors"] + .1*((x > .31) & (x < .43))[:, None].to(x)
    out = render(data)
    return dict(slit=physical(amount, pattern), ordered=out["C"][0], norm=out["N"][0],
                mixed=foreground(data, out), area=foreground(data, out, area=True),
                lanes=foreground(data, out, area=True, separate_rows=True), cells=cells(data))


def crossing(amount):
    """Two separate layers on the centre ray, not neighbours on a continuous surface."""
    d = scene(opacity=.95)
    for k in ("covariance", "opacity", "colors"):
        d[k] = d[k][[20, 61]]
    d["means3D"] = d["colors"].new_tensor([[-d["s"]*amount, 0., amount], [0., 0., 0.]])
    out = render(d)
    return dict(opaque_hit=.9 if amount > 0. else .2, ordered=float(out["C"][0]),
                collapsed=float(foreground(d, out)), ids=out["active"].tolist())


def tests():
    records = []
    for pattern, phase in (("plain", .17), ("edge", .25), ("edge", .17), ("stripe", .25)):
        amount = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        vals = model(amount, pattern, phase)
        levels = {k: float(v.detach()) for k, v in vals.items()}
        rate = {k: float(torch.autograd.grad(x, amount, retain_graph=True)[0]) for k, x in vals.items()}
        plus, minus = [model(amount.detach()+eps, pattern, phase) for eps in (1.e-5, -1.e-5)]
        err = max(abs(float((plus[k]-minus[k]).detach())/2.e-5-rate[k]) for k in rate)
        if err > 2.e-7:
            raise AssertionError("sheet derivative")
        records.append(dict(pattern=pattern, phase=phase, value=levels, dC=rate, max_error=err))
    plain, aligned, _, stripe = [r["dC"] for r in records]
    if not (abs(plain["lanes"]) < 1.e-12 and abs(plain["cells"]) < 1.e-12
            and abs(aligned["slit"]-aligned["cells"]) < 1.e-12
            and abs(stripe["slit"]) > .01 and abs(stripe["cells"]) < 1.e-12):
        raise AssertionError("geometry or material control")
    a, b = crossing(-1.e-4), crossing(1.e-4)
    if not (math.isclose(b["ordered"]-a["ordered"], .7*.95**2) and b["collapsed"] == a["collapsed"]):
        raise AssertionError("visibility event")
    # A known finite angular width on a horizontal plane, as opposed to a moving slit.
    angular_rate = -.3*2.*30.*(1.+.75**2)/(12.*46.875**2)
    return dict(sheet=records, separate_layers=[a, b], finite_vertical_aperture_dC=angular_rate)
