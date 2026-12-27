"""Exact continuous construction and separate numerical checks. No measured image input."""
import numpy as np
from spectra import SUN, VIEW, S, C, T, PITCH, WAVE, PI, LAWS, response, need

H, AMP, R, EDGE = 2., .1, 64., 80.
K = 2*PI/WAVE
T1, T2 = T[:, 0]
STEP = (T1 - T2)*(H - AMP)
LIMIT = AMP*(K + PI/(2*(EDGE-R)))
COUNT = int(np.floor((2*EDGE)/STEP)) + 1


def hill(x):
    a = np.clip((abs(x)-R)/(EDGE-R), 0., 1.)
    b = .5*(1+np.cos(PI*a))
    db = np.where(a < 1., -np.sign(x)*(.5*PI/(EDGE-R))*np.sin(PI*a), 0.)
    return H + AMP*b*np.cos(K*x), AMP*(db*np.cos(K*x) - b*K*np.sin(K*x))


def scale(ls):
    """Worst-case analytic bounds, independent of the detector coordinates."""
    s, c = S[:, 0], C[:, 0]
    a, b = max(abs(s)), max(abs(c))
    one = LIMIT*(abs(s[1]-s[0])/(1-a*LIMIT) + ls*abs(c[1]-c[0])/(1-b*LIMIT))
    log_cap = COUNT*one
    rmin = (1-a*LIMIT)/(np.hypot(1., LIMIT)*(1+b*LIMIT))
    rmax = (1+a*LIMIT)/(1-b*LIMIT)
    level = min(.4, .8*rmin*np.exp(-log_cap))
    cap = [level*np.exp(-log_cap)/rmax, level*np.exp(log_cap)/rmin]
    need(0 < cap[0] < cap[1] < 1, "material range")
    return dict(scale=level, log_bound=log_cap, reflection_min=rmin, reflection_max=rmax,
                global_albedo_bounds=cap)


def ratio(g, v, ls):
    return (1-S[v, 0]*g)/((1-C[v, 0]*g) if ls else np.hypot(1., g))


def material_on_plane(q, ls, level):
    """Walk west via the inverse of the second view. No truncation within support."""
    east_limit = EDGE - T2*H
    period = (T1-T2)*H
    y = q - np.maximum(0., np.ceil((q-east_limit)/period))*period
    acc = np.zeros_like(q)
    for _ in range(COUNT + 1):
        if np.max(y) <= -EDGE - T2*H:
            return level*np.exp(acc)
        x = y + T2*H
        for _ in range(10):
            x = y + T2*hill(x)[0]
        z, g = hill(x)
        need(np.max(abs(x-T2*z-y)) < 1e-12, "inverse map")
        acc += np.log(ratio(g, 1, ls)) - np.log(ratio(g, 0, ls))
        y = x - T1*z
    raise ArithmeticError("backward recurrence exceeded its support bound")


def material_on_hill(x, ls, level):
    z, g = hill(x)
    return material_on_plane(x - T1*z, ls, level)/ratio(g, 0, ls)


def independent_rays(q, v):
    # Direct bracketed solution. Profile and normal formula recoded in detector coordinates.
    low, high = q - 2., q + 2.
    for _ in range(55):
        x = .5*(low+high)
        a = PI*np.maximum(0., abs(x)-64.)/16
        taper = np.where(abs(x) > 80., 0., np.cos(.5*a)**2)
        z = 2. + .1*taper*np.cos(PI*x/8)
        pred = x - VIEW[v, 0]/VIEW[v, 2]*z
        low, high = np.where(pred < q, x, low), np.where(pred < q, high, x)
    grad = -.1*PI/8*taper*np.sin(PI*x/8) - .1*PI/32*np.sign(x)*np.sin(a)*np.cos(PI*x/8)
    need(np.max(abs(pred-q)) < 1.e-12 and np.max(abs(x)) < 80., "ray inversion range")
    need(np.max(abs(grad-hill(x)[1])) < 1.e-12, "normal")
    return x, grad, np.max(abs(pred-q))


def brightness(v, slope, ls):
    normal = np.hypot(1., slope)
    mu0 = (SUN[v, 2] - slope*SUN[v, 0])/normal
    mu = (VIEW[v, 2] - slope*VIEW[v, 0])/normal
    return 2*mu0/(mu0+mu) if ls else mu0


def main():
    need(STEP > 1.4 and max(np.linalg.norm(T, axis=1))*LIMIT < 1 and
         max(np.linalg.norm(S, axis=1))*LIMIT < 1, "positive separation and visibility")
    centers = (np.arange(256) + .5)*.5 - 64.
    node, w = np.polynomial.legendre.leggauss(5)
    q = centers[:, None] + PITCH*node[None, :]/2
    # A stripe field independent of north. The orthogonal box integral equals one.
    x1, x2 = [independent_rays(q, j) for j in range(2)]
    m = np.sqrt(np.mean(hill(centers)[1]**2))
    need(abs(m-AMP*K/np.sqrt(2.)) < 1.e-13, "band RMS")
    out = dict(min_step_m=STEP, terms_bound=COUNT, max_slope_bound=LIMIT,
               slope_rms=m, slope_ms=m*m, slope_ms_flat=0., shape_rms_m=AMP/np.sqrt(2),
               ray_error_m=max(x1[2], x2[2]), laws={})
    for j, name in enumerate(LAWS):
        a, b = response(j)[:, 0]
        need(abs(a*a-b*b) > .001, "outside first-order nullspace")
        limits = scale(j)
        level = limits["scale"]
        base = material_on_plane(q, j, level)
        rows = []
        for v, (x, g, _) in enumerate((x1, x2)):
            rough = material_on_hill(x, j, level)
            image0, image1 = base*brightness(v, 0., j), rough*brightness(v, g, j)
            boxes = image0 @ (w/2)
            boxes1 = image1 @ (w/2)
            peak = float(np.max(abs(image0-image1)))
            delta = float(np.max(abs(boxes-boxes1)))
            need(max(peak, delta) <= 1.e-10 and boxes.std() > 1.e-7, "indistinguishability")
            need(min(rough.min(), base.min()) >= limits["global_albedo_bounds"][0] and
                 max(rough.max(), base.max()) <= limits["global_albedo_bounds"][1], "range check")
            rows.append(dict(view=v+1, point_max=peak, box_max=delta, sampled_box_cv=boxes.std()/boxes.mean(),
                             sampled_plane=[base.min(), base.max()], sampled_hill=[rough.min(), rough.max()],
                             sampled_box_mean=boxes.mean(), sampled_box_std=boxes.std()))
        out["laws"][name] = dict(**limits, first_order_weight=a*a-b*b, images=rows)
    return out
