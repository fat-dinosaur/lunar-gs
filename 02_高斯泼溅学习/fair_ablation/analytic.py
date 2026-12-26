"""Local analytic and implementation checks, no simulator calls."""
import json
import math
from unittest.mock import patch

from control import (HERE, GSD, Pull, candidate, classic, initial, load, np,
                     prior_paths, same_state, torch)

ANG = [-16., 16.]


def pair(n=32):
    y, x = np.mgrid[:n, :n]
    left = .32 + .13*np.sin(.65*x + .07*y) + .02*np.cos(1.2*y)
    right = .53 + .18*np.sin(.65*x + .11*y+.3) + .04*np.cos(.31*x+.5*y)
    return np.stack((left, right)).astype(np.float32)


def gaussian(cur, n, angles, opt):
    render = cur.batch._Renderer(n, n, angles, opt, 6., torch.device("cpu"))
    # Keep camera constants initialized by the candidate; promote arithmetic for FD.
    for k in ("x", "c", "s", "vertical", "psf"):
        t = getattr(render, k)
        if t is not None:
            setattr(render, k, t.double())
    return render


def projection(cur):
    n = 33
    y, x = torch.meshgrid(*[torch.arange(n, dtype=torch.float64)-16]*2, indexing="ij")
    opt = cur.ref._Options(chunk_rows=32)
    gs = gaussian(cur, n, ANG, opt)
    inv = Pull(n, n, ANG, opt, 6., dtype=torch.float64)
    # Use exactly the same floating camera constants for the projection check.
    inv.c, inv.s = gs.c[None], gs.s[None]
    results = []
    for level in (0., .37, -1.25):
        z = torch.full((1, n, n), level, dtype=torch.float64)
        for period in (2, 4, 8, 16, 32):
            g = (.5 + .25*torch.cos((2*math.pi/period)*x+.15*y))[None]
            a = gs(z, g)[0]
            b = inv(z, g)[0]
            valid = gs.inside.expand_as(a)
            err = (a-b)[valid]
            results.append(dict(z_px=level, period=period,
                                max_error=err.abs().max().item(), rms=err.square().mean().sqrt().item()))
    assert max(r["max_error"] for r in results) < 2.e-6
    return results


def derivatives(cur):
    n = 24
    opt = cur.ref._Options()
    y, x = torch.meshgrid(*[torch.arange(n, dtype=torch.float64)-(n-1)/2]*2, indexing="ij")
    h = (.17 + .006*x + .009*y)[None].requires_grad_()
    g = (.39 + .12*torch.sin(.62*x+.11*y) + .07*torch.cos(.25*y))[None].requires_grad_()
    ref = torch.tensor(pair(n)[None], dtype=h.dtype)
    directions = [(torch.cos(.33*x+.2*y)[None], torch.zeros_like(g)),
                  (torch.zeros_like(h), torch.sin(.48*x+.16*y)[None])]
    full = {}
    for name, render in (("gs", gaussian(cur, n, ANG, opt)),
                         ("pull", Pull(n, n, ANG, opt, 6., dtype=h.dtype)),
                         ("spline", Pull(n, n, ANG, opt, 6., True, dtype=h.dtype))):
        def data(z, gray):
            residual = render(z, gray)[0] - ref
            return .5*.04**2 * (((1 + (residual/.04)**2).sqrt()-1)*render.inside).sum()
        grad = torch.autograd.grad(data(h, g), (h, g))
        for key, (dz, dg) in zip(("height", "gray"), directions, strict=True):
            auto = ((grad[0]*dz).sum()+(grad[1]*dg).sum()).item()
            with torch.no_grad():
                eps = 1.e-5
                finite = ((data(h+eps*dz, g+eps*dg)-data(h-eps*dz, g-eps*dg))/(2*eps)).item()
            rel = abs(auto-finite)/max(1.e-10, abs(auto))
            full[name+"_"+key] = dict(auto=auto, finite=finite, relative=rel)
            assert abs(auto) > 1.e-6 and rel < 1.e-5
    # Test the actual strip objective plus both priors against one full graph.
    data = pair(32)
    args = initial(cur, data, ANG)
    start = candidate(cur, args, ANG)
    start.opt = cur.ref._Options(chunk_rows=7)
    start.render.opt = start.opt
    start._grad()
    z, g = start.z, start.gray
    err = start.render(z, g)[0] - start.target
    combined = .5*.04**2 * (((1+(err/.04)**2).sqrt()-1)*start.render.inside).sum()
    combined = combined + start.lam*cur._prior(z, start.w, 2)
    combined = combined + .5*start.gamma*sum(g.diff(dim=i).square().sum() for i in (1, 2))
    combined = combined + .1*(start.outside*(g-start.gray_start).square()).sum()
    grad = torch.autograd.grad(combined, (z, g))
    err = [float((t.grad-v).abs().max()) for t, v in zip((z, g), grad, strict=True)]
    assert max(err) < 2.e-7
    full["strip_max_abs_z_g"] = err
    return full


def state_checks(cur):
    data = pair()
    args = initial(cur, data, ANG)
    gs = candidate(cur, args, ANG)
    # Refuse even construction of a splat renderer on the inverse path.
    with patch.object(cur.batch, "_Renderer", side_effect=AssertionError("Gaussian invoked")), \
            patch.object(cur.ref, "_Splat", side_effect=AssertionError("splat invoked")):
        pull = classic(cur, args, ANG)
        same_state(gs, pull)
        pull.run(3)
    ref = prior_paths(cur, gs, steps=10)
    anchor = candidate(cur, args, ANG, anchor=True)
    anchor.run(10)
    anchor_delta = float((ref[2]-anchor.z.detach()[0]).abs().max())
    assert anchor_delta < 1.e-6
    gs.run(10)
    output = cur.fit_scene(data, ANG, GSD, steps=10, seed=11, device="cpu")
    a = gs.read(args[1], GSD)
    err = max(float(abs(a[k][0]-v).max()) for k, v in output.items())
    assert err == 0
    return dict(steps=10, max_anchor_difference_px=anchor_delta, api_max_error=err,
                non_splat_without_renderer=True)


def preprocessing(cur):
    raw = pair()
    data, z, g, opt = initial(cur, raw, ANG)
    on = candidate(cur, (data, z, g, opt), ANG)
    off = cur._Descent(data, ANG, GSD, z, g, opt, 2, .02, True, False, False, False)
    assert torch.equal(on.z, off.z) and torch.equal(on.gray, off.gray)
    med = np.median(raw.astype(float), axis=(1, 2))
    corrected = np.median(on.target.numpy()[0], axis=(1, 2))
    np.testing.assert_allclose(corrected, np.sqrt(med.prod()), rtol=2.e-7)
    changes = {key: float((getattr(on, key)-getattr(off, key)).abs().max())
               for key in ("target", "w", "inv_z")}
    assert min(changes.values()) > 0
    # Separate the effect of scene-wide intensity scaling from relative balance.
    at_half = initial(cur, raw*.5, ANG)
    half = candidate(cur, at_half, ANG)
    return dict(raw_medians=med.tolist(), balanced_medians=corrected.tolist(), max_changes=changes,
                a_on=1/on.inv_z[0, 0, 0].item(), a_off=1/off.inv_z[0, 0, 0].item(),
                a_half=1/half.inv_z[0, 0, 0].item(), weight_half_max=float((on.w-half.w).abs().max()))


def spectrum(cur):
    out = []
    for angle in (4., 16.):
        angles = [-angle, angle]
        state = candidate(cur, initial(cur, pair(), angles), angles)
        # This a is a preconditioner scale, not a measured Hessian.
        ratio = (1/state.inv_z[0, 0, 0].item()) / state.reference
        for weight in (.003, .25, 1.):
            rho0 = .25**2/math.sqrt(weight)
            for scale in (1., ratio):
                a = state.reference*scale
                rho1 = a/(state.lam*.25**2*math.sqrt(weight))
                rho2 = math.sqrt(a/(state.lam*weight))
                if scale == 1.:
                    np.testing.assert_allclose([rho1, rho2], rho0)
                out.append(dict(angle=angle, weight=weight, precision_ratio=scale,
                                rho_first=rho1, rho_second=rho2))
    n = 32
    y, x = torch.meshgrid(*[torch.arange(n, dtype=torch.float64)]*2, indexing="ij")
    plane = (x*.125-y*.0625)[None].requires_grad_()
    w = torch.ones_like(plane)
    true_energy = cur._prior(plane, w, 2)
    assert true_energy == 0
    q, eig = cur._dct(n, plane.device)
    freq = q.double() @ plane.detach()[0] @ q.T.double()
    surrogate = .5*(freq.square() * (eig[:, None]+eig)**2).sum().item()
    assert surrogate > 0
    return dict(reference_vs_scale=out, affine_prior=true_energy.item(),
                affine_dct_surrogate=surrogate)


def visibility(cur):
    n = 41
    opt = cur.ref._Options()
    x = torch.arange(n, dtype=torch.float64) - n//2
    z = torch.where(x >= 0, 4., -4.).double().expand(1, n, n)
    radiance = (x >= 0).double().expand_as(z).clone().requires_grad_()
    pull = Pull(n, n, [16.], opt, 6., dtype=z.dtype)
    gs = gaussian(cur, n, [16.], opt)
    results = {}
    for name, render in (("pull", pull), ("gs", gs)):
        center = render(z, radiance, camera=False)[0][0, 0, n//2, n//2]
        grad, = torch.autograd.grad(center, radiance)
        results[name] = dict(pixel=center.item(), far_derivative=grad[..., x < 0].sum().item())
    # Even a single visible hit still interpolates across the material edge.
    # The limiting zero is for a sharp step with no interpolation.
    assert all(0 <= row["far_derivative"] <= 1 for row in results.values())
    # At a layer knot the finite one-sided derivatives need not agree.
    knot = torch.zeros_like(z)
    knot[0, n//2, n//2] = .5
    knot.requires_grad_()
    def pixel(h):
        return gs(h, radiance, camera=False)[0][0, 0, n//2, n//2]
    basis = torch.zeros_like(z)
    basis[0, n//2, n//2] = 1.e-5
    grad, = torch.autograd.grad(pixel(knot), knot)
    results["layer_knot"] = dict(left=(pixel(knot)-pixel(knot-basis)).item()/1.e-5,
                                 right=(pixel(knot+basis)-pixel(knot)).item()/1.e-5,
                                 autograd=grad[0, n//2, n//2].item())
    return results


def main():
    cur, _ = load()
    out = {}
    for test in (projection, derivatives, state_checks, preprocessing, spectrum, visibility):
        out[test.__name__] = test(cur)
        print(test.__name__, "ok", flush=True)
    (HERE/"analytic.json").write_text(json.dumps(out, indent=2)+"\n",
                                      encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
