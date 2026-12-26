"""Analytic checks only. Locking does not import terrain or fit any scene."""
import argparse
import itertools
import json

from solver import GSD, HERE, Scene, digest, hessian, np, torch
from experiment import ARMS, CONFIGS, LOCK, snapshot


def pair(n):
    y, x = np.mgrid[:n, :n]
    return np.stack((.33+.16*np.sin(.51*x+.03*y)+.03*np.cos(.13*y),
                     .54+.19*np.sin(.51*x-.04*y)+.05*np.cos(.13*y))).astype("<f4")


def run():
    assert len(ARMS) == 32 and len(set(ARMS)) == 32 and len(CONFIGS) == 14
    scene = Scene(pair(32), 16)
    z0, c0 = scene.z0.clone(), scene.c0.clone()
    assert torch.equal(scene.paths[0][0], torch.tensor(pair(32)))
    assert not torch.equal(scene.paths[0][1], scene.paths[1][1])
    assert not torch.equal(scene.inv_z[0], scene.inv_z[1])
    raw = np.median(pair(32).astype(float), axis=(1, 2))
    np.testing.assert_allclose(np.median(scene.paths[1][0].numpy(), axis=(1, 2)),
                               np.sqrt(raw.prod()), rtol=1.e-6)
    # If T is off, switching W with H=0 must be inert. At z_0 an anchor adds no gradient.
    kw = dict(checkpoints=(1, 5))
    results = {}
    negative = 0.
    for renderer in ("gs", "pull"):
        a = scene.fit(renderer, 0, 0, 0, 1, 1, **kw)
        b = scene.fit(renderer, 0, 0, 0, 0, 1, **kw)
        assert np.array_equal(a[5], b[5])
        c = scene.fit(renderer, 0, 1, 0, 1, 1, **kw)
        assert np.array_equal(a[1], c[1]) and not np.array_equal(a[5], c[5])
        for t, anchor, curvature in itertools.product((0, 1), repeat=3):
            ref = scene.fit("none", 1, anchor, curvature, 1, 1, **kw)
            cut = scene.fit(renderer, t, anchor, curvature, 1, 1, detached=True, **kw)
            negative = max(negative, float(abs(ref[5]-cut[5]).max()/GSD))
    assert negative <= 1.e-6
    assert torch.equal(scene.z0, z0) and torch.equal(scene.c0, c0)
    results["cut_max_px"] = negative
    # Constant-height sheets: discrete radiance response in the common detector window.
    n = 64
    y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    scene = Scene(pair(n), 16)
    maximum = 0.
    for period, level in itertools.product((4, 8, 16, 32), (-1.25, .17, 0.)):
        z = torch.full_like(scene.z0, level)
        g = .5+.18*torch.cos(x*(2*torch.pi/period)+.12*y)
        a = scene.gs(z, g)
        b = scene.cam(z[None], g[None])[0][0]
        err = (a-b).abs()[scene.cam.inside.expand_as(a)].max().item()
        maximum = max(maximum, err)
    results["flat_max_gray"] = maximum
    assert maximum <= 2.e-6, maximum
    # Check the independent layered renderer against a local finite difference.
    y, x = y.double(), x.double()
    s = Scene(pair(32), 16)
    s.cam.vertical = s.cam.vertical.double()
    s.cam.psf = s.cam.psf.double()
    s.gs.c, s.gs.s = s.gs.c.double(), s.gs.s.double()
    h = (.18+.002*x[:32, :32]).requires_grad_()
    g = (.4+.1*torch.sin(.73*x[:32, :32]+.1*y[:32, :32])).requires_grad_()
    def objective(h, g):
        pred = s.gs(h, g)
        r = (pred-s.paths[1][0])/.04
        return .5*.04**2*((torch.sqrt(1+r.square())-1)*s.cam.inside).sum()
    grads = torch.autograd.grad(objective(h, g), (h, g))
    for name, dz, dg in (("z", torch.sin(.17*x[:32, :32]), torch.zeros_like(g)),
                         ("gray", torch.zeros_like(h), torch.cos(.23*y[:32, :32]))):
        eps = 1.e-5
        exact = sum((a*b).sum().item() for a, b in zip(grads, (dz, dg), strict=True))
        fd = (objective(h+eps*dz, g+eps*dg)-objective(h-eps*dz, g-eps*dg)).item()/(2*eps)
        results[name+"_fd_error"] = abs(exact-fd)
        assert abs(exact-fd) < 1.e-7
    assert hessian((x+2*y)/8, torch.ones_like(x)) == 0
    assert hessian(x*y, torch.ones_like(x)) == (n-1)**2
    # At one step, changing a single gain path cannot mutate either of the other inputs.
    probe = Scene(pair(32), 16)
    cached = [v for p in probe.paths for v in p[:2]] + probe.inv_z
    before = [v.clone() for v in cached]
    errors = []
    for t, w, q in itertools.product((0, 1), repeat=3):
        z = probe.z0.detach().clone().requires_grad_()
        r = (probe.gs(z, probe.c0)-before[2*t])/.04
        loss = .5*.04**2*((torch.sqrt(1+r.square())-1)*probe.cam.inside).sum()
        loss = loss + probe.k*hessian(z, before[2*w+1])
        grad, = torch.autograd.grad(loss, z)
        dz = (-.55*probe.solve(grad, before[4+q])).clamp(-.4, .4)
        expected = (probe.z0+dz).clamp(-6., 6.).numpy()*GSD
        actual = probe.fit("gs", t, 0, 1, w, q, checkpoints=(1,))[1]
        errors.append(float(abs(expected-actual).max()))
    assert all(torch.equal(a, b) for a, b in zip(before, cached, strict=True))
    results["gain_cube_first_step_max_m"] = max(errors)
    assert max(errors) < 1.e-6
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    evidence = run()
    print(evidence)
    if args.lock:
        with LOCK.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(snapshot(), f, indent=2)
            f.write("\n")
        print(digest(LOCK))
