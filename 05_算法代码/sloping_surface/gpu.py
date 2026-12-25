"""Run the unchanged official 9c5c202 Python/CUDA package using verified local files."""
import hashlib
import importlib.util
import json
import sys

import torch
import numpy as np

from grid import HERE, CACHE, K, Z0, G, B, OP, F, code, xy, designs, label, save, out


def initialize():
    probe = HERE.parent/"official_probe"
    pkg = CACHE/"objects"/"diff_gaussian_rasterization"
    lock = json.loads((probe/"evidence.json").read_text(encoding="utf8"))["environment"]
    for name, key in (("_C.pyd", "extension_sha256"), ("__init__.py", "package_sha256")):
        if hashlib.sha256((pkg/name).read_bytes()).hexdigest() != lock[key]:
            raise RuntimeError("Use the original locked build")
    if hashlib.sha256((probe/"probe.py").read_text("utf8").encode()).hexdigest() != lock["script_sha256"]:
        raise RuntimeError("Source mismatch")
    spec = importlib.util.spec_from_file_location("official_probe", probe/"probe.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


p = initialize()


def op(d):
    args = p.ordered.official_inputs(d)
    colors = args["inputs"]["colors_precomp"].requires_grad_()
    cov = args["inputs"]["cov3D_precomp"].requires_grad_()
    g = p.gs
    model = g.GaussianRasterizer(raster_settings=g.GaussianRasterizationSettings(**args["settings"]))
    image, radii, _ = model(**args["inputs"])
    return image, radii, colors, cov


def base(delta):
    d = p.ordered.scene(device="cuda", dtype=torch.float32)
    xyz = d["means3D"].detach().clone()
    xyz[:, 2] += delta*xyz[:, 1]
    d["means3D"] = xyz.requires_grad_()
    d["colors"][:, 1] = 1.
    d["bg"][1] = 0.
    rgb, _, colors, _ = op(d)
    trace = p.trace(rgb, (32, 32), len(xyz))
    c, a = rgb[:2, 32, 32]
    n = (c-(1.-a)*B)/a
    dc, wt = torch.autograd.grad(c, (xyz, colors), retain_graph=True)
    dn, = torch.autograd.grad(n, (xyz,))
    ids = trace["ids"]
    weights = wt[:, 0].tolist()
    active = [i for i in ids if weights[i] > 0.]
    return (dict(delta=delta, C=float(c.detach()), N=float(n.detach()),
                 dC=float((dc[:, 2].double()*xyz[:, 1].detach()).sum()),
                 dN=float((dn[:, 2].double()*xyz[:, 1].detach()).sum()), gap=trace["min_gap"],
                 active=" ".join(map(str, active))), (ids, active))


def calibrate(path):
    from physics import physical
    main, state = base(0.)
    steps = []
    for h in (.004, .002, .001):
        low, a = base(-h)
        high, b = base(h)
        steps.append(dict(main, h=h, fixed=int(a == state == b),
                          fdC=(high["C"]-low["C"])/(2*h), fdN=(high["N"]-low["N"])/(2*h)))
    save(path/"base.csv", steps)
    save(path/"physics.csv", physical())
    print(steps[0])
    if (abs(main["dC"]-.04864481) > 2e-5 or abs(main["dN"]-.05468459) > 2e-5
            or not all(r["fixed"] and max(abs(r["fdC"]-r["dC"]), abs(r["fdN"]-r["dN"])) < 4e-4
                       for r in steps[:2])):
        raise RuntimeError("Revisit developmental calibration")


def cuda(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def case(n, q, i, j, folder):
    x, y = xy(n, i, j)
    count = len(x)
    d = p.ordered.scene(dtype=torch.float32, device="cuda")
    xyz = cuda(np.column_stack([x, y, Z0+K*y])).requires_grad_()
    a = (1.25/n)**2
    shape = cuda([[a, 0., 0.], [0., a, K*a], [0., K*a, K*K*a+(.1/n)**2]]).repeat(count, 1, 1)
    colors = cuda(np.column_stack([.5+G*y, np.ones_like(y), code(np.arange(count))]))
    d.update(means3D=xyz, covariance=shape, colors=colors, size=(9*q, 9*q), focal=F*q,
             opacity=cuda(np.full(count, OP)), bg=cuda([B, 0., 0.]))
    img, radii, _, cov = op(d)
    patch = img[:, 4*q:5*q, 4*q:5*q].reshape(3, -1).double()
    red, coverage, _ = patch
    score = (((red-B*(1.-coverage))/coverage-.5)/G).mean()
    # Only written fields in the geometry state are read.
    if int(radii.min()) <= 0:
        raise ValueError("Centre missing before projection")
    context = img.grad_fn
    geom, bins, image = context.saved_tensors[-3:]
    r = context.num_rendered
    f, b, it = torch.float32, torch.uint8, torch.int32
    dep, _, _, mu, _, con = p.layout(geom, [(count, f), (3*count, b), (count, it),
                                          (2*count, f), (6*count, f), (4*count, f)])
    side = 9*q
    size = side**2
    stride = (side+15)//16
    trans, last, spans = p.layout(image, [(size, f), (size, it), (stride*stride*2, it)])
    ids, = p.layout(bins, [(r, it)])
    mid = slice(4*q, 5*q)
    arr = dict(image=patch, mu=mu.view(count, 2), con=con.view(count, 4), depth=dep, radii=radii,
               seq=ids, spans=spans.view(-1, 2), T=trans.view(side, side)[mid, mid].flatten(),
               last=last.view(side, side)[mid, mid].flatten())
    cpu = {name: tensor.detach().cpu().numpy() for name, tensor in arr.items()}
    gm, gc = torch.autograd.grad(score, (xyz, cov))
    dm = float((gm[:, 2].double()*xyz[:, 1].detach().double()).sum())
    # Packed order xx,xy,xz,yy,yz,zz. One yz derivative, already symmetric.
    ds = float((a*(gc[:, 4].double()+2.*K*gc[:, 5].double())).sum())
    np.savez_compressed(folder/(label(n, q, i, j)+".npz"), **cpu)
    return dict(key=label(n, q, i, j), n=n, q=q, ix=i, iy=j, num=count,
                A_min=float(coverage.min().detach()), mean=float(score.detach()),
                center=dm, shape=ds, slope=dm+ds, radius_min=int(radii.min()))


def run(path):
    folder = path/"gpu_rays"
    folder.mkdir()
    rows = []
    for spec in designs():
        rows.append(case(*spec, folder))
        if len(rows) % 16 == 0:
            print("GPU", len(rows), torch.cuda.max_memory_reserved(), flush=True)
    save(path/"gpu.csv", rows)
    print(p.gpu_sample())


if __name__ == "__main__":
    if sys.argv[2] == "calibrate":
        calibrate(out())
    else:
        run(out())
