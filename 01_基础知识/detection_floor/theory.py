"""Gaussian two-point experiment on (view, row, column) arrays."""
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri


def norm(x):
    return float(np.linalg.norm(x.ravel()))


def whiten_axis(x, r, axis, transpose):
    """Inverse Cholesky of the unit-variance AR(1) correlation, or its transpose."""
    if not r:
        return x
    a = np.moveaxis(x, axis, 0)
    out = a.copy()
    scale = math.sqrt(1-r*r)
    if transpose:
        out[1:] = a[1:] / scale
        out[:-1] -= r * a[1:] / scale
    else:
        out[1:] = (a[1:] - r * a[:-1]) / scale
    return np.moveaxis(out, 0, axis)


@dataclass(frozen=True)
class Noise:
    sigma: float
    gamma: float
    rho: float

    def __post_init__(self):
        if not (0 < self.sigma < math.inf and abs(self.gamma) < 1 and abs(self.rho) < 1):
            raise ValueError("positive definite covariance required")

    def W(self, image, transpose=False):
        x = image / self.sigma
        for axis, r in enumerate((self.rho, self.gamma, self.gamma)):
            x = whiten_axis(x, r, axis, transpose)
        return x

    def operator_bound(self):
        g = abs(self.gamma)
        return (1+g)/(1-g)/math.sqrt(1-abs(self.rho))/self.sigma

    def score_sd(self, weights):
        # Independent check with the covariance itself, no full 4802² matrix.
        def corr(n, r):
            return r**np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        k = corr(weights.shape[-1], self.gamma)
        v = corr(2, self.rho)
        cw = (v @ (k @ weights @ k).reshape(2, -1)).reshape(weights.shape)
        return self.sigma * math.sqrt(float(np.sum(weights*cw)))


def targets(cfg):
    za = float(ndtri(1-cfg["alpha"]))
    return {"z_alpha": za, "d_accuracy": 2*float(ndtri(cfg["accuracy"])),
            "d_power": za + float(ndtri(cfg["power"]))}


def performance(d, za):
    """Equal-cost accuracy and best detection probability at fixed size."""
    return dict(d=d, accuracy=float(ndtr(d/2)), error=float(ndtr(-d/2)),
                power=float(ndtr(d-za)), miss=float(ndtr(za-d)))


def span_remove(signal, columns):
    # Even if numerically dependent the final observer is checked on both classes.
    matrix = np.column_stack([v.ravel() for v in columns])
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    u = u[:, s > 1.e-11*s[0]]
    z = signal.ravel()
    return (z-u@(u.T@z)).reshape(signal.shape)


def independent_views(field):
    return [np.stack((field, np.zeros_like(field))), np.stack((np.zeros_like(field), field))]


def free_offsets(delta, noise):
    return norm(span_remove(noise.W(delta), [noise.W(b) for b in
                                             independent_views(np.ones_like(delta[0]))]))


def finite_experiment(pair, refined, noise, cfg):
    h0, h1 = pair
    delta = h1["image"] - h0["image"]
    t = targets(cfg)
    d = norm(noise.W(delta))
    do = free_offsets(delta, noise)
    model = performance(d, t["z_alpha"])
    model.update(kl_nats=d*d/2, sigma_max_accuracy=noise.sigma*d/t["d_accuracy"],
                 sigma_max_power=noise.sigma*d/t["d_power"], offset_d=do,
                 offset_plus_balls=performance(max(0., do-2*cfg["radius_per_class_whitened"]),
                                              t["z_alpha"]),
                 refinement_norm=norm(noise.W((refined[1]["image"]-refined[0]["image"])-delta)))
    for suffix, h in (("flat", h0), ("pit", h1)):
        tangent = 2*h["dimage_drelief"]
        model["tangent_d_"+suffix] = norm(noise.W(tangent))
        model["tangent_error_"+suffix] = norm(noise.W(delta-tangent))
    return model


def observer(pair, settings, noise):
    """A feasible, not necessarily optimal score, removing plane harmonics per view."""
    theta = math.radians(settings["angle"])
    axis = (np.arange(settings["n"]) - settings["n"]//2) * settings["spacing"]
    x, y = np.meshgrid(axis, axis)
    s = math.cos(theta)*x + math.sin(theta)*y
    t = -math.sin(theta)*x + math.cos(theta)*y
    fields = [np.ones_like(s)]
    for u in (t/7.3, t/16.4, s/8.1+t/27., s/5.8-t/12.7):
        fields.extend([np.cos(2*np.pi*u), np.sin(2*np.pi*u)])
    basis = [noise.W(v) for field in fields for v in independent_views(field)]
    white = span_remove(noise.W(pair[1]["image"]-pair[0]["image"]), basis)
    a = noise.W(white, transpose=True)
    a -= a.mean(axis=(1, 2), keepdims=True)
    sd = noise.score_sd(a)
    if not sd > 0:
        raise ArithmeticError("degenerate observer")
    return a / sd


def material_bounds(strength, transverse):
    """Bounds on ||grad R|| and ||Hess R||_op by plane-wave amplitudes."""
    terms = [(.039*strength, math.hypot(1/8.1, 1/27)),
             (.023*strength, math.hypot(1/5.8, 1/12.7))]
    if transverse:
        terms += [(.045, 1/7.3), (.027, 1/16.4)]
    return tuple(sum(a*(2*math.pi*k)**power for a, k in terms) for power in (1, 2))


def curvature(settings, amplitude, strength, *, shift):
    """Componentwise C² bounds for the unlit, aligned discrete sensor only."""
    if settings["light"] or settings["skew_deg"] or settings["shadow"]:
        raise ValueError("bounds require unlit aligned views")
    a = math.tan(math.radians(settings["half_angle_deg"]))
    k1, k2 = math.exp(-.5)/6, 1/36
    m = 1-amplitude*a*k1
    g, h = material_bounds(strength, transverse=shift)
    if shift:
        p = settings["spacing"]
        return h*(p/m)**2 + g*a*amplitude*k2*p*p/m**3
    return h*(a/m)**2 + g*a*(2*a*k1/m**2 + amplitude*a*a*k2/m**3)


def bracket(pair, bank, settings, cfg, noise, strength):
    """True row-bias grid alternates knots and withheld midpoints; only knots fit bounds."""
    a = observer(pair, settings, noise)
    opt = cfg["robust"]
    shifts = opt["row_bias_px"]
    step = (shifts[1]-shifts[0])/opt["intervals"]
    lo, hi = opt["gain"]
    score = np.einsum("vhij,ij->vh", bank[:, :, 0], a[0])
    score2 = np.einsum("vhij,ij->vh", bank[:, :, 1], a[1])
    ranges = []
    for j, depth in enumerate(cfg["depths_m"]):
        fixed = score[:, j]
        if not np.allclose(fixed, fixed[0], atol=1e-12, rtol=0.):
            raise ArithmeticError("view 1 must be fixed")
        knots = score2[::2, j]
        checks = score2[1::2, j]
        gap = float(np.max(np.abs(checks-(knots[1:]+knots[:-1])/2)))
        second = curvature(settings, depth, strength, shift=True)
        remainder = second*float(abs(a[1]).sum())*step**2/8
        if gap > remainder+1.e-9:
            raise ArithmeticError("row interpolation check")
        corners = np.outer([lo, hi], knots)
        c = [lo*fixed[0], hi*fixed[0]]
        pad = hi*remainder
        ranges.append(dict(lower=float(min(c)+corners.min()-pad),
                           upper=float(max(c)+corners.max()+pad),
                           interp_bound=remainder, midpoint_error=gap))
    margin = ranges[1]["lower"]-ranges[0]["upper"]
    d_hi = lo*free_offsets(pair[1]["image"]-pair[0]["image"], noise)
    if margin > d_hi+1.e-10 or abs(noise.score_sd(a)-1.) > 1.e-10:
        raise ArithmeticError("observer normalization or minimax bracket")
    za = targets(cfg)["z_alpha"]
    return dict(score_ranges=ranges, score_sd=noise.score_sd(a), signed_margin=margin,
                lower=performance(max(0., margin), za), upper=performance(d_hi, za),
                midpoint_threshold=(ranges[1]["lower"]+ranges[0]["upper"])/2,
                size_threshold=ranges[0]["upper"]+za)
