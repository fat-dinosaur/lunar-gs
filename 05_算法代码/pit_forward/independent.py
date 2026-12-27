"""Checks in the moon-fixed frame. No imports of the implementation internals."""
import numpy as np
import repeat_projection as rp
from repeat_projection._source import geometry as geo

R = 1737400.
ORIGIN = geo.world(*geo.coordinates("primary", 0., 0.))
U = ORIGIN / np.linalg.norm(ORIGIN)
E = np.cross([0., 0., 1.], U)
E /= np.linalg.norm(E)
N = np.cross(U, E)
AXES = np.column_stack([E, N, U])


def unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def rot(v, angle):
    """Rodrigues rotation in the original lunar frame, active around U."""
    t = np.deg2rad(angle)
    return (v*np.cos(t) + np.cross(U, v)*np.sin(t)
            + ((v@U)*(1.-np.cos(t)))[..., None]*U)


def mmax(x):
    return float(np.max(np.abs(x)))


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def native(view, sub):
    j = np.arange(96*sub, dtype=float)
    u, v = np.meshgrid((j+.5)/sub-.5+view.sample0, (j+.5)/sub-.5+view.line0)
    return u, v


def raw_sun(epoch, frames, sub):
    """One independent solar position per distinct native subline, geometric light."""
    out = []
    with geo.pair("primary", epoch) as raw:
        for f in frames:
            cam = raw[f.camera.pid]
            t = f.line0+(np.arange(96*sub)+.5)/sub-.5
            out.append(np.stack([1000.*geo.sp.spkpos("SUN", cam.et(float(v)),
                                                    "MOON_ME_DE421", "NONE", "MOON")[0]
                                 for v in t]))
    check(geo.sp.ktotal("ALL") == 0, "kernel cleanup")
    return out


def reference(group):
    # Reconstruct the public stream contract separately from model.py.
    def rng(s):
        return np.random.default_rng(np.random.SeedSequence([29, group, s]))
    w, cx, cy = rng(0).uniform([4., -1., -1.], [7., 1., 1.])
    d = rng(1).uniform(.8, 2.4)
    k = rng(2)
    length = np.exp(np.log(3.)+(np.arange(24)+k.random(24))*np.log(8.)/24.)
    az, phase = k.random(24)*2*np.pi, k.random(24)*2*np.pi
    fx, fy = np.cos(az)/length, np.sin(az)/length

    def shape(x, y):
        h = -d*np.exp(-.5*(np.hypot(x-cx, y-cy)/w)**2)
        return h, h*(cx-x)/w**2, h*(cy-y)/w**2

    def rho(x, y):
        v = np.sin(2*np.pi*(x[..., None]*fx+y[..., None]*fy)+phase)
        return .4+.08*np.mean(v, axis=-1)

    return (d, w, cx, cy), length, shape, rho


def bisect(view, sub, group, pit):
    """A non-Newton near-shell intersection for selected whole native pixel boxes."""
    k = np.array([0, 14, 31, 41, 44, 46, 47, 48, 49, 50, 52, 56, 64, 80, 95])
    pick = ((k*sub)[:, None]+np.arange(sub)).ravel()
    u, v = (a[np.ix_(pick, pick)] for a in native(view, sub))
    shape = reference(group)[2]
    ray = rp.rays(view.camera, u, v)
    check(ray.valid.all(), "ray mask")
    c, d = rot(ray.origin, view.rotation_deg), rot(ray.direction, view.rotation_deg)

    def shell(h):
        p, ok = rp.intersect(view.camera, u, v, h)
        check(ok.all(), "shell mask")
        return np.linalg.norm(p-ray.origin, axis=-1)

    left, right = shell(0.)-.000001, shell(-2.4)+.000001

    def evaluate(t):
        p = c + d*t[..., None]
        r = np.linalg.norm(p, axis=-1)
        x, y = (p@E)*R/r, (p@N)*R/r
        h = shape(x, y)[0] if pit else 0.
        return r-R-h, x, y

    check(evaluate(left)[0].min() > 0. and evaluate(right)[0].max() < 0., "bracket")
    for _ in range(39):
        mid = (left+right)/2
        high = evaluate(mid)[0] > 0.
        left, right = np.where(high, mid, left), np.where(high, right, mid)
    err, x, y = evaluate((left+right)/2)
    check(mmax(err) < 5.e-9, "bisection convergence")
    return k, pick, x, y


def light(zx, zy, sun, view, law):
    n = unit(np.stack([-zx, -zy, np.ones_like(zx)], axis=-1))
    a, b = n@sun, n@view
    return a if law == "lambert" else a/(a+b)


def box_error(pair, j, group, world, a1, sample):
    """Independent radiance and pixel-box implementation at bisection samples."""
    v, sub = pair.views[j], pair.sub
    k, _, x, y = sample
    _, _, shape, rho = reference(group)
    _, zx, zy = shape(x, y)
    mat = rho(x, y)
    zeros = np.zeros_like(zx)
    if world == "M":
        mat *= (light(zx, zy, a1.sun, a1.view, pair.law)
                /light(zeros, zeros, a1.sun, a1.view, pair.law))
    if world != "P":
        zx, zy = zeros, zeros
    val = mat*light(zx, zy, v.sun, v.view, pair.law)
    avg = sum(val[l::sub, s::sub] for l in range(sub) for s in range(sub))/sub**2
    return mmax(avg-v.image[np.ix_(k, k)])


def image_order(arr):
    return arr.transpose(0, 2, 1, 3).reshape(arr.shape[0]*arr.shape[2], -1)


def surface(view, sub, hit, sample, suns, a2_angle):
    """Forward closure and varying illumination / exact radial normal on all subpixels."""
    x, y, z, zx, zy = (image_order(a) for a in hit[:5])
    _, pick, xx, yy = sample
    diff = np.hypot(x[np.ix_(pick, pick)]-xx, y[np.ix_(pick, pick)]-yy)
    u, v = native(view, sub)
    proj = view.project(x, y, z)
    check(proj.valid.all(), "projected mask")
    px = np.hypot(u-proj.sample, v-proj.line)
    raw = rp.rays(view.camera, u, v)
    check(raw.valid.all(), "subpixel mask")
    scan = rot(-raw.direction, view.rotation_deg)
    sh, ok = rp.intersect(view.camera, u, v, z)
    check(ok.all(), "surface shell mask")
    p = rot(sh, view.rotation_deg)
    m = unit(p)
    # Check the opposite map, including the change in reference radius.
    discrepancy = np.hypot(R*(m@E)-x, R*(m@N)-y)
    true_sun = rot(unit(suns[:, None, :]-p), a2_angle)
    g = zx[..., None]*E+zy[..., None]*N
    n = unit(m-(R/(R+z))[..., None]*(g-(g*m).sum(-1)[..., None]*m))
    i_exact, e_exact = (n*true_sun).sum(-1), (n*scan).sum(-1)
    i_const = light(zx, zy, view.sun, view.view, "lambert")
    e_const = light(zx, zy, view.view, view.sun, "lambert")
    check(i_exact.min() > 0. and e_exact.min() > 0., "illumination domain")
    return dict(bisect_xy_m=mmax(diff), shell_xy_m=mmax(discrepancy),
                forward_px=mmax(px), radial_m=mmax(np.linalg.norm(p, axis=-1)-R-z),
                sun_chord=mmax(np.linalg.norm(true_sun@AXES-view.sun, axis=-1)),
                view_chord=mmax(np.linalg.norm(scan@AXES-view.view, axis=-1)),
                normal_chord=mmax(np.linalg.norm(n-unit(U-g), axis=-1)),
                lambert_unit=mmax(i_exact-i_const),
                ls_unit=mmax(i_exact/(i_exact+e_exact)-i_const/(i_const+e_const)))
