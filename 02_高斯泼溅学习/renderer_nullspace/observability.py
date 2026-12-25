"""Supplement: project out free material at Z=0 and test the mixed derivative."""
from measure import DT, H, W, X, Y, HERE, F, camera, fields, image, json, peak, torch
from scalar import slopes


def psf_matrix(n, taps):
    eye = torch.eye(n, dtype=DT)[:, None]
    radius = len(taps)//2
    padded = F.pad(eye, (radius, radius), mode="replicate")
    return F.conv1d(padded, taps[None, None])[:, 0].T


def operators(cam, mask):
    """At a flat zero height both views have exactly the same material map."""
    idx = torch.arange(H)
    y = idx[:, None]-idx[None, :]
    V = cam.vertical.flatten()[(2+y).clamp(0, 4)]*(y.abs() <= 2)
    V = V/V.sum(1, keepdim=True)
    c = cam.c.flatten()[0]
    u = X+c*(cam.q-X)
    K = torch.exp(-.5*((cam.q[:, None]-u)/(.5*c))**2)
    K *= (cam.q[:, None]-u.round()).abs() <= 2
    K /= K.sum(1, keepdim=True).clamp_min(1e-20)
    taps = cam.psf[0, 0].sum(0)
    return psf_matrix(H, taps)@V, (psf_matrix(W, taps)@K)[mask]


def jvp(cam, renderer, g, d):
    def forward(t):
        return image(renderer, cam, t*d, g)
    return torch.autograd.functional.jvp(forward, torch.tensor(0., dtype=DT),
                                          torch.tensor(1., dtype=DT))[1]


def norms(v):
    return dict(max=peak(v), rms=float(v.square().mean().sqrt()))


def observe():
    cam = camera()
    mask = cam.inside[0, 0]
    g, d, gx, _, _ = fields()
    A, B = operators(cam, mask)
    out = dict(rows=H, kept_columns=int(mask.sum()), rank_A=int(torch.linalg.matrix_rank(A)),
               rank_B=int(torch.linalg.matrix_rank(B)))
    for name, gray, height in (("vertical", g, d), ("horizontal", gx, torch.ones_like(d))):
        out[name] = {}
        for k in ("Layers", "Pull", "fixed"):
            J = jvp(cam, k, gray, height)[:, :, mask]
            common, odd = (J[1]+J[0])/2, (J[1]-J[0])/2
            # An infinitesimal unconstrained material update, not a fitted height.
            delta_g = -torch.linalg.pinv(A)@common@torch.linalg.pinv(B).T
            response = image(k, cam, d*0, delta_g)[:, :, mask]
            out[name][k] = dict(total=norms(J), common=norms(common), odd=norms(odd),
                                material_only_max=peak(delta_g),
                                projected=norms(J+response),
                                cancellation_error=peak(response+common))
    # The directional mixed derivative for g = .1 + a*d, z=t*d at a=t=0.
    result = {}
    for k in ("Layers", "Pull", "fixed"):
        t, a = [torch.tensor(0., dtype=DT, requires_grad=True) for _ in range(2)]
        value = image(k, cam, t*d, .1+a*d, False)[1, Y, X]
        dz = torch.autograd.grad(value, t, create_graph=True)[0]
        result[k] = float(torch.autograd.grad(dz, a)[0])
    result["expected_Layers"] = slopes(X, Y, W, d[:, 0].tolist(), d[:, 0].tolist(), 0., 20.)["autograd"]
    out["mixed_center_pre_psf"] = result
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    target = HERE/"observability.json"
    data = (json.dumps(observe(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if args.write:
        target.write_bytes(data)
    if target.read_bytes() != data:
        raise ValueError("supplement differs")
    print(data.decode())
