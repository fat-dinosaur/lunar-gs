"""E012 synthetic single-pixel probes. No imported or compiled rasterizer."""
import math
import torch


def scene(delta=0., *, s=.75, H=30., phase=.17, sigma=(1.15, .95, .15),
          same=False, common=False, dtype=torch.float64, device="cpu",
          bg=.05, opacity=.18, aa=False):
    """Positive y first; the height direction is z[0:41] or all z for common."""
    opts = dict(dtype=dtype, device=device)
    x = (.5*torch.arange(-20, 21, **opts)+phase).repeat(2)
    top = (torch.arange(82, device=device) < 41).to(dtype)
    speed = torch.ones_like(top) if common else top
    centers = torch.stack((x, top-.5, .37*top+delta*speed), dim=1)
    if not centers.requires_grad:
        centers.requires_grad_()
    gray = .9*torch.ones_like(top) if same else torch.where(top > 0, x.new_tensor(.9), x.new_tensor(.2))
    colors = gray[:, None].repeat(1, 3)
    covariance = torch.diag(x.new_tensor(sigma)**2).repeat(82, 1, 1)
    radius = math.hypot(1., s)
    u, v = 1./radius, s/radius
    # World-to-camera rows are right, increasing y, forward. Determinant -1.
    view = x.new_tensor([[u, 0., v, 0.], [0., 1., 0., 0.],
                         [v, 0., -u, radius*H], [0., 0., 0., 1.]])
    return dict(means3D=centers, covariance=covariance, colors=colors,
                opacity=torch.full_like(top, float(opacity)), bg=x.new_full((3,), float(bg)),
                view=view, camera=x.new_tensor([-s*H, 0., H]), focal=H*(1+s*s), size=(65, 65),
                aa=aa, speed=speed, s=s, H=H)


def _det(m):
    return m[:, 0, 0]*m[:, 1, 1]-m[:, 0, 1]*m[:, 1, 0]


def project(data, *, lowpass=.3, w_eps=1.e-7):
    """Project full symmetric world covariances. Culling is applied after projection."""
    means, view = data["means3D"], data["view"]
    width, height = data["size"]
    f = data["focal"]
    cam = means @ view[:3, :3].T + view[:3, 3]
    depth = cam[:, 2]
    near_ok = depth > .2
    d = torch.where(near_ok, depth, torch.ones_like(depth))
    size = means.new_tensor([width, height])
    xy = cam[:, :2]
    mu = (size-1.)*.5 + xy*(f/(d+w_eps))[:, None]
    limit = 1.3*size/(2.*f)
    ratio = xy/d[:, None]
    limited = torch.clamp(ratio, -limit, limit)
    basis = view[:2, :3][None, :, :] - limited[:, :, None]*view[2, :3]
    jac = basis*(f/d)[:, None, None]
    screen = jac @ data["covariance"] @ jac.transpose(1, 2)
    filtered = screen+lowpass*torch.eye(2, dtype=screen.dtype, device=screen.device)
    det2 = _det(filtered)
    det_ok = det2 > 0
    det_safe = torch.where(det_ok, det2, torch.ones_like(det2))
    ratio_det = _det(screen)/det_safe
    gain = torch.sqrt(ratio_det.clamp_min(.000025)) if data["aa"] else torch.ones_like(d)

    # A rounded bounding radius schedules whole 16 x 16 tiles. It is not a radial mask.
    mid = .5*(filtered[:, 0, 0]+filtered[:, 1, 1])
    radius = torch.ceil(3.*torch.sqrt(mid+torch.sqrt((mid**2-det2).clamp_min(.1))))
    grid = torch.ceil(size/16.)
    start = torch.minimum(torch.trunc((mu-radius[:, None])/16.).clamp_min(0.), grid)
    end = torch.minimum(torch.trunc((mu+radius[:, None]+15.)/16.).clamp_min(0.), grid)
    visible = near_ok & det_ok & (end > start).all(dim=1)
    return dict(depth=depth, near_ok=near_ok, mu=mu, jac=jac, screen=screen, M=filtered,
                gain=gain, det=det_safe, radius=torch.where(visible, radius, torch.zeros_like(radius)),
                start=start, end=end, visible=visible, tangent_clamped=(limited != ratio),
                aa_floor=(ratio_det < .000025) & data["aa"])


def footprint(data, proj, pixel, *, tile=True, alpha_min=1./255):
    """Pixel at integer (column, row). Keep the entire projected trace for auditing."""
    mu, m = proj["mu"], proj["M"]
    if any(not 0 <= p < size for p, size in zip(pixel, data["size"], strict=True)):
        raise ValueError("pixel out of frame")
    p = mu.new_tensor(pixel)
    block = torch.floor(p/16.)
    present = ((block >= proj["start"]) & (block < proj["end"])).all(dim=1)
    present = proj["visible"] & present if tile else proj["near_ok"]
    # w = M^-1 (mu - p); analytic 2x2 inverse avoids a batched solver.
    r = mu-p
    a = m[:, 1, 1]*r[:, 0] - m[:, 0, 1]*r[:, 1]
    b = m[:, 0, 0]*r[:, 1] - m[:, 1, 0]*r[:, 0]
    w = torch.stack((a, b), dim=1)/proj["det"][:, None]
    power = -.5*(r*w).sum(dim=1)
    raw = data["opacity"]*proj["gain"]*torch.exp(power)
    limited = raw.clamp_max(.99)
    gate = present & (power <= 0.) & (limited >= alpha_min)
    alpha = torch.where(gate, limited, torch.zeros_like(limited))
    return dict(present=present, w=w, power=power, raw=raw, capped=(raw >= .99), gate=gate, alpha=alpha)


def composite(alpha, colors, bg, keys, *, stop=1.e-4):
    """Front-to-back. Reject the first item that would take T below the threshold."""
    ids = torch.argsort(keys.detach(), stable=True)
    a = alpha[ids]
    trial = torch.cumprod(1.-a, dim=0)
    allowed = trial >= stop
    a = torch.where(allowed, a, torch.zeros_like(a))
    trans = torch.cumprod(1.-a, dim=0)
    before = torch.cat((a.new_ones(1), trans[:-1]))
    weights = a*before
    t = trans[-1]
    coverage = 1.-t
    signal = (weights[:, None]*colors[ids]).sum(dim=0)
    normalized = torch.where(coverage > 0., signal/coverage, torch.full_like(signal, torch.nan))
    return dict(C=signal+t*bg, A=coverage, N=normalized, T=t, ids=ids, allowed=allowed,
                active=ids[a > 0.], ordered_alpha=a, before=before, weights=weights)


def render(data, pixel=(32, 32), *, order="center", tile=True, alpha_min=1./255,
           lowpass=.3, w_eps=1.e-7, stop=1.e-4):
    """One pixel. Alternative keys and thresholds are diagnostics, not the baseline."""
    proj = project(data, lowpass=lowpass, w_eps=w_eps)
    footprint_data = footprint(data, proj, pixel, tile=tile, alpha_min=alpha_min)
    if order == "center":
        keys = proj["depth"]
    elif order == "reverse":
        keys = -proj["depth"]
    elif order == "plane":
        # All horizontal planes along a single downward ray order by descending height.
        keys = -data["means3D"][:, 2]
    else:
        raise ValueError(order)
    result = composite(footprint_data["alpha"], data["colors"], data["bg"], keys, stop=stop)
    return dict(**proj, **footprint_data, **result)


def row(data, y=32, **options):
    """Small reference implementation, intentionally not a full image rasterizer."""
    return torch.stack([render(data, (x, y), **options)["C"] for x in range(data["size"][0])])


def _axes(data):
    """Scale/rotation option only for diagonal covariance. Quaternion order wxyz."""
    cov = data["covariance"]
    diag = cov.diagonal(dim1=-2, dim2=-1)
    if not torch.equal(torch.diag_embed(diag), cov):
        raise ValueError("use the covariance interface for rotated ellipsoids")
    q = cov.new_zeros((len(cov), 4))
    q[:, 0] = 1.
    return torch.sqrt(diag).contiguous(), q


def official_inputs(data, *, axes=False):
    """Keyword arguments for an external 9c5c202 installation. No backend invocation."""
    means = data["means3D"]
    width, height = data["size"]
    tx, ty = width/(2*data["focal"]), height/(2*data["focal"])
    near, far = .2, max(100., 4.*data["H"])
    p = means.new_tensor([[1./tx, 0., 0., 0.], [0., 1./ty, 0., 0.],
                          [0., 0., far/(far-near), -near*far/(far-near)], [0., 0., 1., 0.]])
    settings = dict(image_height=height, image_width=width, tanfovx=tx, tanfovy=ty,
                    bg=data["bg"].contiguous(), scale_modifier=1.,
                    viewmatrix=data["view"].T.contiguous(),
                    projmatrix=(p @ data["view"]).T.contiguous(), sh_degree=0,
                    campos=data["camera"].contiguous(), prefiltered=False,
                    debug=False, antialiasing=data["aa"])
    inputs = dict(means3D=means.contiguous(), means2D=torch.zeros_like(means, requires_grad=True),
                  colors_precomp=data["colors"].contiguous(), opacities=data["opacity"][:, None].contiguous())
    if axes:
        inputs["scales"], inputs["rotations"] = _axes(data)
    else:
        inputs["cov3D_precomp"] = data["covariance"][:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]].contiguous()
    return dict(settings=settings, inputs=inputs)


def gsplat_inputs(data, *, axes=False):
    """Equivalent camera and Gaussian inputs for external gsplat v1.5.3, not identical branches."""
    width, height = data["size"]
    means, f = data["means3D"], data["focal"]
    k = means.new_tensor([[f, 0., width*.5], [0., f, height*.5], [0., 0., 1.]])
    result = dict(means=means, quats=None, scales=None, opacities=data["opacity"], colors=data["colors"],
                  viewmats=data["view"][None], Ks=k[None], width=width, height=height, near_plane=.2,
                  eps2d=.3, tile_size=16, packed=False, backgrounds=data["bg"][None], render_mode="RGB",
                  rasterize_mode="antialiased" if data["aa"] else "classic")
    if axes:
        result["scales"], result["quats"] = _axes(data)
    else:
        result["covars"] = data["covariance"]
    return result
