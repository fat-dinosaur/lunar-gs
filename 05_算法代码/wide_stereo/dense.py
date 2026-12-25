"""Local radial depth sweep and explicit matched baselines for E007."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import median_filter, uniform_filter

from sweep import cropped, H_MIN, H_MAX

SPACING = 2.
N = 97
HALO = 8
LEVELS = np.arange(-80., 80.01, 2.)


def grid(n=N, step=SPACING):
    if n % 2 != 1:
        raise ValueError("odd centred grid")
    axis = (np.arange(n) - n//2)*step
    return np.meshgrid(axis, axis)


def patch_correlation(a, b, diam):
    """Sliding ZNCC. Undefined values or incomplete windows never vote."""
    def avg(q):
        return uniform_filter(q, (1, diam, diam), output=np.float64, mode="constant")

    ok = np.isfinite(a) & np.isfinite(b)
    good = avg(ok) > 1.-1e-9
    x, y = (np.where(ok, v, 0.).astype(float) for v in (a, b))
    mx, my = avg(x), avg(y)
    vx, vy = avg(x*x)-mx*mx, avg(y*y)-my*my
    good &= (vx > 1.e-14) & (vy > 1.e-14)
    den = np.sqrt(np.maximum(vx*vy, 0.))
    return np.divide(avg(x*y)-mx*my, den, where=good, out=np.full_like(den, np.nan))


def volume(views, strips, h, bias, levels=LEVELS):
    """Physical row solver and bilinear sampling for every 2 m hypothesis and ground post."""
    local = cropped(views, strips, h, bias)
    layers = [x.filtered(.52, 6.) for x in local]
    e, s = grid(N+2*HALO)
    ray = views[0].grid.radial(e, s)
    cost = []
    for begin in range(0, len(levels), 8):
        heights = h+levels[begin:begin+8, None, None]
        a, b = [im.sample(v.project(ray, heights), beta)
                for im, v, beta in zip(layers, views, (0., bias))]
        corr = .65*patch_correlation(a, b, 9)+.35*patch_correlation(a, b, 17)
        corr = np.where((heights >= H_MIN) & (heights <= H_MAX), corr, np.nan)
        cost.append(corr[:, HALO:-HALO, HALO:-HALO].astype(np.float32))
    return np.concatenate(cost), local


def winner(cost, levels=LEVELS):
    """Return continuous height offsets, a matching mask and a runner-up separation."""
    if len(levels) != cost.shape[0] or len(levels) < 3 or not np.allclose(np.diff(levels), 2.):
        raise ValueError("2 metre samples required")
    a = np.where(np.isfinite(cost), cost, -2.)
    j = np.argmax(a, axis=0)
    i, k = np.indices(j.shape)
    below, peak, above = [a[np.clip(j+off, 0, len(levels)-1), i, k].astype(float) for off in (-1, 0, 1)]
    denom = 2*peak-below-above
    ok = ((j > 0) & (j < len(levels)-1) & (peak > .2) &
          (below > -1.01) & (above > -1.01) & (denom > 1.e-7))
    d = np.divide(above-below, denom, where=ok, out=np.zeros_like(peak))
    raw = levels[j]+d
    rivals = np.max(np.where(np.abs(levels[:, None, None]-levels[j]) >= 12., a, -2.), axis=0)
    gap = np.where(ok & (rivals >= -1.01), peak-rivals, 0.)
    return np.where(ok, raw, np.nan), peak, gap


def local_plane(z, score, gap):
    """A robust plane in metres, plus east/south slopes. Fit only reliable winners."""
    e, s = grid()
    use = (np.isfinite(z) & (score >= .45) & (gap >= .05) &
           (e*e+s*s <= 90.**2))
    if np.count_nonzero(use) < 500:
        raise ValueError("plane_support")
    m = np.column_stack((np.ones(use.sum()), e[use], s[use]))
    y = z[use]
    b = np.array([np.median(y), 0., 0.])
    weight = np.minimum(gap[use]/.2, 1.) * score[use]**2
    for _ in range(8):
        r = y-m@b
        scale = max(1., 1.4826*np.median(np.abs(r)))
        w = weight / (1+(r/(2.*scale))**2)
        b = np.linalg.solve(m.T@(m*w[:, None]), m.T@(w*y))
    if not np.isfinite(b).all() or np.linalg.norm(b[1:]) > .8:
        raise ValueError("steep_or_unstable_plane")
    return b[0]+b[1]*e+b[2]*s, b


def robust_initial(raw, plane, score, gap):
    """Discard unsupported disparities. Reject isolated jumps without painting the holes."""
    r = raw-plane
    use = np.isfinite(raw) & (score >= .32) & (np.abs(r) <= 59.) & (gap >= .025)
    med = median_filter(np.where(use, r, 0.), size=5, mode="nearest")
    support = uniform_filter(use.astype(float), size=5, mode="nearest")
    # The median is only a diagnostic. No height is filled from neighbours or the plane.
    use &= (support >= .64-1e-9) & (np.abs(r-med) <= 5.)
    return np.where(use, r, np.nan)


def plane_images(views, local, plane, bias):
    """Inverse-rectify both original strips onto exactly the same inclined reference plane."""
    e, s = grid()
    ray = views[0].grid.radial(e, s)
    return np.stack([im.sample(v.project(ray, plane), b)
                     for v, im, b in zip(views, local, (0., bias))])


def geometry_motion(views, plane):
    """Spatially varying inverse chart motion, including cross terms, in m/m.

    d g_rect / d h = (d pixel_plane / d g)^-1 d pixel / d h.
    Centred differences in the interior. Use one-sided derivatives at the edges.
    """
    e, s = grid()
    result = []
    for view in views:
        ray = view.grid.radial(e, s)
        def uv(z):
            return np.stack(view.project(ray, z, diagnostics=True), axis=-1)
        ys, xs = np.gradient(uv(plane), SPACING, axis=(0, 1), edge_order=2)
        j = np.stack((xs, ys), axis=-1)
        dz = (uv(plane+2.)-uv(plane-2.))*.25
        if not np.isfinite(j).all() or np.any(np.abs(np.linalg.det(j)) < .015):
            raise ValueError("singular_plane")
        g = np.linalg.solve(j, dz[..., None])[..., 0]
        if not np.isfinite(g).all():
            raise ValueError("nonfinite_motion")
        result.append(g)
    return np.stack(result)


def initial(views, strips, height_m, bias_px):
    v, local = volume(views, strips, height_m, bias_px)
    z, score, gap = winner(v)
    plane, coeff = local_plane(z, score, gap)
    resid = robust_initial(z, plane, score, gap)
    if not np.any(np.isfinite(resid)):
        raise ValueError("no_clean_winners")
    ref = plane+height_m
    images = plane_images(views, local, ref, bias_px)
    slopes = geometry_motion(views, ref)
    return dict(raw=z+height_m, peak=score, gap=gap, plane=ref, plane_offset_es=coeff,
                residual_init_m=resid, stereo=ref+resid, images=images, slopes=slopes)


def refine_bundle(initial_bundle, steps=40):
    """The two fitted baselines share the same numerical and physical inputs."""
    src = str(Path(__file__).resolve().parent.parent)
    if src not in sys.path:
        sys.path.insert(0, src)
    from relief_update import refine

    a = initial_bundle
    outputs = {}
    for key, use_photo in (("prior", False), ("gs", True)):
        fit = refine(a["images"], a["residual_init_m"], a["slopes"], gsd_m=SPACING,
                     steps=steps, device="cpu", max_abs_m=60., max_update_m=2.5,
                     anchor=.00020, curvature=.00065, affine=True, photo=use_photo)
        outputs[key] = fit["residual_m"]+a["plane"]
        for name in ("valid", "usable", "coverage"):
            outputs[key+"_"+name] = fit[name]
    return outputs
