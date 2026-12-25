"""Post hoc localization. Read the frozen tables, leave the official kernels untouched."""
import csv
import sys

from tangent import HERE, ROOT, View, engine, ordered, render, save, torch
from physical import VIEWS


def one(sigma, aa, delta):
    d = ordered.scene(s=0., bg=0., opacity=.5, sigma=(sigma, sigma, .2),
                      aa=aa, dtype=torch.float32, device="cuda")
    d["means3D"] = d["means3D"].new_tensor([[0., 0., delta]], requires_grad=True)
    d["colors"] = d["colors"].new_ones((1, 3))
    for key in ("covariance", "opacity"):
        d[key] = d[key][:1]
    args = ordered.official_inputs(d)
    colors = args["inputs"]["colors_precomp"].requires_grad_()
    gs = engine.gs
    op = gs.GaussianRasterizer(raster_settings=gs.GaussianRasterizationSettings(**args["settings"]))
    rgb, _, _ = op(**args["inputs"])
    c = rgb[0, 32, 32]
    z, w = torch.autograd.grad(c, (d["means3D"], colors))
    return float(c.detach()), float(z[0, 2]), int(w[0, 0] > 0.)


def isolate(sigma, aa):
    s, w = sigma*sigma, .3
    center = one(sigma, aa, 0.)
    target = .5*s/(s+w) if aa else .5
    j = s*w/(30.*(s+w)**2) if aa else 0.
    shifted = j*(s+w)**4/(s*(s+2*w)**3)
    row = dict(sigma=sigma, aa=int(aa), C=center[0], expected=target, J=center[1], exact=j, shifted=shifted)
    tests = [center[2] == 1, abs(row["C"]-target) <= 2.e-6]
    for k, h in enumerate((.01, .02)):
        lo = one(sigma, aa, -h)
        hi = one(sigma, aa, h)
        fd = (hi[0]-lo[0])/(2.*h)
        row.update({f"low{k}": lo[0], f"high{k}": hi[0], f"fd{k}": fd})
        tests.append(lo[2] == 1 and hi[2] == 1 and abs(fd-j) <= 1.e-5)
    if aa:
        tests.extend((abs(center[1]-j) > 5e-5, abs(center[1]-shifted) <= 2e-6))
    else:
        tests.append(abs(center[1]) <= 1e-7)
    return dict(row, ok=int(all(tests)))


def ratio(m):
    def det(a):
        return a[:, 0, 0]*a[:, 1, 1] - a[:, 0, 1]*a[:, 1, 0]
    return det(m)/det(m+.3*torch.eye(2, dtype=m.dtype))


def localize(row):
    s, phase, j0 = float(row["s"]), float(row["phase"]), float(row["J"])
    black = render(s, phase, "y", True, 0., 0., True)
    g = (float(row["P"])-black["C"])/black["T"]
    d = ordered.scene(s=s, phase=phase, aa=True, bg=g)
    q = ordered.render(d)
    xyz = d["means3D"]
    if q["aa_floor"].any():
        raise RuntimeError("Gain floor requires a separate case")
    c, gain = q["C"][0], q["gain"]
    dj, dg = torch.autograd.grad(c, (xyz, gain), retain_graph=True)
    # Same forward, same derivative of sqrt at its original argument.
    # Evaluate only the inner determinant-ratio derivative at M instead of S.
    diff = ratio(q["M"]) - ratio(q["screen"])
    correction, = torch.autograd.grad(diff, xyz, grad_outputs=dg/(2.*gain.detach()))
    ordinary = float(dj[:41, 2].sum())
    shifted = ordinary + float(correction[:41, 2].sum())
    if abs(ordinary-float(row["J64"])) > 1.e-12:
        raise RuntimeError("The unmodified baseline did not reproduce")
    return dict(j=int(row["j"]), s=s, official=j0, explicit=ordinary, shifted=shifted,
                prior_error=abs(ordinary-j0), shifted_error=abs(shifted-j0),
                ok=int(abs(shifted-j0) <= 2.e-5))


def paths(row):
    for k, s in enumerate(VIEWS):
        if row[f"fixed{k}"] == "1":
            continue
        obj = View(row["case"], int(row["j"]), s)
        base = obj.center
        for tag in ("tau", "step"):
            trial = obj.sample(float(row[tag]))
            lost = sorted(set(base["active"])-set(trial["active"]))
            added = sorted(set(trial["active"])-set(base["active"]))
            yield dict(case=row["case"], j=int(row["j"]), s=s, endpoint=tag, delta=float(row[tag]),
                       tile_same=int(base["ids"] == trial["ids"]),
                       active_same=int(base["active"] == trial["active"]),
                       lost=" ".join(map(str, lost)), added=" ".join(map(str, added)))


def read(name):
    with (HERE/name).open("r", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def margins(row):
    # Retrospective branch-interior check for the continuous FP64 reference.
    s, phase, jac = float(row["s"]), float(row["phase"]), float(row["J64"])
    b = render(s, phase, "y", False, 0., 0., True)
    bg = (float(row["P"])-b["C"])/b["T"]
    d = ordered.scene(s=s, phase=phase, bg=bg)
    q = ordered.render(d)
    centers, depth, mu = d["means3D"], q["depth"], q["mu"]
    z, _ = torch.sort(depth)
    cam = centers @ d["view"][:3, :3].T + d["view"][:3, 3]
    clamp = 1.3*65/(2*d["focal"])-(cam[:, :2]/depth[:, None]).abs()
    m = q["M"]
    u = (m[:, 0, 0]+m[:, 1, 1])*.5
    discr = u*u-q["det"]
    radius = 3.*torch.sqrt(u+torch.sqrt(discr.clamp_min(.1)))
    ext = q["radius"][:, None]
    edges = torch.cat(((mu-ext)/16., (mu+ext+15.)/16.))
    raw = q["raw"]
    checks = {
        "depth": (z[1:]-z[:-1]).min(), "near": depth.min()-.2,
        "clamp": clamp.min(), "det": q["det"].min(),
        "discr": (discr-.1).abs().min(), "radius": (radius-radius.round()).abs().min(),
        "tile": (edges-edges.round()).abs().min(), "power": -q["power"].max(),
        "alpha": (raw-1./255.).abs().min(), "cap": .99-raw.max(),
        "stop": q["T"]-1.e-4, "background": min(bg-.05, .95-bg),
    }
    exact = torch.autograd.grad(q["C"][0], centers)[0][:41, 2].sum()
    if abs(float(exact)-jac) > 1e-12:
        raise RuntimeError("Branch mismatch")
    return dict(s=s, j=0, Pprime=float(row["dP"]), J64=jac, **{k: float(torch.as_tensor(v, dtype=torch.float64).detach())
                                                                 for k, v in checks.items()})


def main(tag):
    if not tag.isidentifier() or not tag.isascii():
        raise ValueError(tag)
    dest = ROOT/("tangent_"+tag)
    dest.mkdir()
    controls = [isolate(s, aa) for s in (.2, .4, 1., 2.) for aa in (False, True)]
    matrix = [localize(row) for row in read("views.csv") if row["case"] == "aa"]
    modes = [trial for row in read("pairs.csv") if "path" in row["failures"].split() for trial in paths(row)]
    save(dest/"single.csv", controls)
    save(dest/"aa.csv", matrix)
    save(dest/"path.csv", modes)
    save(dest/"margin.csv", [margins(r) for r in read("views.csv") if r["case"] == "main" and r["j"] == "0"])
    print("single:", sum(x["ok"] for x in controls), len(controls))
    print("aa:", sum(x["ok"] for x in matrix), len(matrix))
    print("path endpoints:", len(modes))
    print(torch.cuda.max_memory_reserved(), engine.gpu_sample())


if __name__ == "__main__":
    main(sys.argv[1])
