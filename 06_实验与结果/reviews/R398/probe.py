"""R398. Initialization and a local training step, not a blind-case optimizer."""
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy import ndimage as nd

lab = runpy.run_path(str(Path(__file__).with_name("predict.py")))
gs = lab["gs"]


def diagonal():
    u = np.array([0., 2., 4.])
    depth = 100./(10.+.25*u)
    shape = (17, 21)
    pair = gs.Pair(np.full(shape, .5), np.full(shape, .5), np.full(shape, np.nan),
                   100., 1., 8., 8.)
    d = pair.old.copy()
    d[8, 8:13:2] = 100./depth
    slopes = np.zeros((*shape, 2))
    slopes[:, :, 0] = .25
    for alpha, sigma in ((.8, 2.2), (.85, .9)):
        weights = (alpha*np.exp(-.5*(u/sigma)**2))[::-1]
        w = weights*np.r_[1., np.cumprod(1-weights)[:-1]]
        analytic = w @ depth[::-1]/w.sum()
        field = gs.lift(pair, d, slopes, np.full_like(slopes, sigma), np.full(shape, .04))
        field["alpha"][:] = alpha
        _, coverage, rendered = gs.render(pair, field, 0)
        print("three kernels", sigma, "unfiltered", analytic, "filtered", rendered[8, 8],
              "mid", coverage[8, 9])


def take_step(pair, state):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    # No device or default settings are changed outside this process.
    u, _ = gs.project(pair, state, 0)
    ids = np.argsort(((u-[64., 24.])**2).sum(1))[:45]
    sample = {k: v[ids].copy() for k, v in state.items()}
    params = [torch.tensor(sample[k], requires_grad=True)
              for k in ("xyz", "scale", "quat", "gray", "alpha")]
    points = torch.tensor(np.mgrid[22:27, 62:67][::-1].reshape(2, -1).T.copy())
    pix = [points, points-torch.tensor([8., 0.])]
    target = [torch.tensor(img[p[:, 1].long().numpy(), p[:, 0].long().numpy()])
              for img, p in zip((pair.left, pair.right), pix)]
    order = torch.tensor(np.lexsort((sample["id"], sample["xyz"][:, 2])))

    def loss(fields):
        xyz, scale, quat, gray, alpha = fields
        w, x, y, z = torch.nn.functional.normalize(quat, dim=1).T
        rot = torch.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                           2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                           2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
        factor = rot*scale[:, None, :]
        energy = torch.tensor(0.)
        for side in (0, 1):
            d = (xyz[:, :2]-torch.tensor([side*pair.B, 0.]))/xyz[:, 2:3]
            uv = pair.f*d+torch.tensor([pair.cx, pair.cy])
            jac = torch.cat([torch.eye(2).expand(len(d), -1, -1), -d[:, :, None]], 2)
            fac = (jac @ factor)*(pair.f/xyz[:, 2, None, None])
            inv = torch.linalg.inv(fac @ fac.transpose(1, 2)+.125**2*torch.eye(2))
            diff = pix[side]-uv[:, None, :]
            q = ((diff @ inv)*diff).sum(2)
            a = ((alpha[:, None]*torch.exp(-.5*q))*(q <= 9.))[order]
            t = torch.cumprod(torch.cat([torch.ones_like(a[:1]), 1-a[:-1]]), 0)
            image = (a*t*gray[order, None]).sum(0)
            energy = energy+((image-target[side])**2).mean()
        return energy

    before = loss(params)
    before.backward()
    norms = np.array([float(x.grad.norm()) for x in params])
    assert np.isfinite(norms).all() and np.all(norms > 0)
    print("gradient norms", norms)
    with torch.no_grad():
        updated = [x-1e-6*x.grad/x.grad.norm().clamp(min=1e-12) for x in params]
        updated[1].clamp_(min=1e-10)
        updated[2] = torch.nn.functional.normalize(updated[2], dim=1)
        for i in (3, 4):
            updated[i].clamp_(min=0., max=1.)
        after = loss(updated)
        for k, value in zip(("xyz", "scale", "quat", "gray", "alpha"), updated):
            sample[k] = value.numpy()
    saved = gs.reload_field(gs.dump(sample))
    check = [torch.tensor(saved[k]) for k in ("xyz", "scale", "quat", "gray", "alpha")]
    print("one training step", float(before.detach()), float(after), float(loss(check)))
    assert torch.allclose(after, loss(check), rtol=1e-10) and after < before


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    diagonal()
    shape = (48, 128)
    left = nd.gaussian_filter(np.random.default_rng(398).uniform(size=shape), .7)
    right = np.roll(left, -8, axis=1)
    old = np.full(shape, np.nan)
    old[::3, ::3] = 8.
    pair = gs.Pair(left, right, old, 100., .08, 64., 24.)
    args = [getattr(pair, key) for key in lab["INPUTS"]]
    if sys.argv[1:] == ["--vab"]:
        import psutil
        t = perf_counter()
        outputs = gs.vab(pair)
        print("five branches", perf_counter()-t, len(outputs))
        info = psutil.Process().memory_info()
        print("process peak MiB", getattr(info, "peak_wset", info.rss)/1024**2)
        return
    for sparse in (True, False):
        t = perf_counter()
        payload, source = gs.reconstruct(*args, lab["classic"], sparse=sparse)
        field = gs.reload_field(payload)
        assert field is not None
        print("sparse", sparse, "n", len(field["id"]), "seconds", perf_counter()-t)
        assert np.all(source[pair.known] == -1)
        if not sparse:
            assert len(field["id"]) == old.size
    blank = np.full(shape, .5)
    blob, _ = gs.reconstruct(blank, blank, None, *args[3:], lab["classic"])
    print("uniform no anchors empty", blob is None)
    assert blob is None
    take_step(pair, field)


if __name__ == "__main__":
    main()
