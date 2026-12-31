"""R388. Inverse of an isolated perspective ray maximum, CPU only.

Coordinates are pixels, the left camera centre is the origin, right camera at
(B,0,0) in metres. All widths are Gaussian standard deviations.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import field
else:
    import field


@dataclass(frozen=True)
class Camera:
    f: float = 800.
    baseline: float = 1.

    def matrix(self, xyz):
        """Jacobian to left x, right x, shared y, principal point at zero."""
        x, y, z = xyz
        if min(self.f, self.baseline, z) <= 0:
            raise ValueError("camera or cheirality")
        return self.f/z*np.array([[1., 0., -x/z], [1., 0., (self.baseline-x)/z],
                                  [0., 1., -y/z]])

    def center(self, peak):
        u, v, d = peak
        if d <= 0:
            raise ValueError("stereo peak order")
        return np.array([u, v, self.f])*self.baseline/d

    def lift(self, peak, c):
        xyz = self.center(peak)
        inverse = np.linalg.solve(self.matrix(xyz), np.eye(3))
        return xyz, inverse @ c @ inverse.T


def cov3(sl, sr, sv, kl, kr, rho):
    """Covariance of (left x, right x, shared y) in the tangent frame."""
    if min(sl, sr, sv) <= 0 or abs(rho) >= 1:
        raise ValueError("non-SPD")
    return np.array([[sl**2, rho*sl*sr, 0.], [rho*sl*sr, sr**2, 0.], [0., 0., 0.]]) + (
        sv**2*np.outer([kl, kr, 1.], [kl, kr, 1.]))


def project(c):
    sv = np.sqrt(c[2, 2])
    k = c[:2, 2]/sv**2
    a = c[:2, :2]-np.outer(k, k)*sv**2
    widths = np.sqrt(np.diag(a))
    return np.array([*widths, sv, *k, a[0, 1]/widths.prod()])


def ray_value(cam, xyz, cov, pixel, eye):
    """Independent physical-space projection, not using the inverse formula."""
    o = np.zeros_like(pixel, dtype=float)
    o[..., 0] = np.asarray(eye)*cam.baseline
    delta = np.concatenate((xyz[:2]-o, np.full_like(o[..., :1], xyz[2])), axis=-1)
    direction = np.concatenate((pixel/cam.f, np.ones_like(o[..., :1])), axis=-1)
    inv = np.linalg.inv(cov)
    weighted = direction @ inv
    t = np.maximum(0., (weighted*delta).sum(-1)/(weighted*direction).sum(-1))
    gap = delta-direction*t[..., None]
    return np.exp(-.5*((gap @ inv)*gap).sum(-1))


def axes(cov):
    val, rot = np.linalg.eigh((cov+cov.T)/2)
    rot = rot[:, ::-1].copy()
    if val[0] <= 0:
        raise ValueError("non-SPD")
    rot[:, -1] *= np.sign(np.linalg.det(rot))
    return np.sqrt(val[::-1]), rot


def one_state(xyz, cov, opacity=.9, gray=.75):
    s, r = axes(cov)
    q = Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]
    out = dict(xyz=np.array([xyz]), scale=s[None], quat=q[None],
               alpha=np.array([opacity]), gray=np.array([gray]),
               id=np.array([17], np.int64), born=np.array([0], np.int64),
               parent=np.array([-1], np.int64))
    field.validate(out)
    return out


DIRECTIONS = np.array([[1., 0.], [0., 1.], [1., 1.]])
PROBES = DIRECTIONS[:, None, None, :]*np.array([1., 2.])[None, :, None, None]*np.array(
    [1., -1.])[None, None, :, None]


def pairs(values):
    """Return a marginal, the odd coefficient, three directional eta estimates.

    Do not require positive recovered eta for an independently usable odd term.
    """
    if (values.shape != (3, 2, 2) or not np.isfinite(values).all()
            or values.min() <= 0 or values.max() >= 1):
        raise ValueError("normalization")
    rec = -.5 / np.log(values)
    mean = rec.mean(axis=-1)
    half = (rec[:, :, 0]-rec[:, :, 1])/2
    slope = (mean[:, 0]-mean[:, 1])/.75
    if min(slope) <= 0:
        raise ValueError("radii inconsistent")
    odd = (half*[1., 2.]).mean(axis=1)/(2*slope)
    eta = mean[:, 0]-slope-slope*odd**2
    xx, yy, diag = 1/slope
    cross = (diag-xx-yy)*.5
    hess = np.array([[xx, cross], [cross, yy]])
    np.linalg.cholesky(hess)
    return np.linalg.inv(hess), odd[:2], eta


def stereo_pairs(obs, disparity):
    left, right = [pairs(x) for x in obs]
    a, b = [np.linalg.det(c)/c[1, 1] for c, _, _ in (left, right)]
    g = .5*(a*(1-disparity*left[1][0])+b*(1+disparity*right[1][0]))
    sv = np.sqrt(.5*(left[0][1, 1]+right[0][1, 1]))
    kl, kr = [c[0, 1]/c[1, 1] for c, _, _ in (left, right)]
    return np.array([np.sqrt(a), np.sqrt(b), sv, kl, kr, g/np.sqrt(a*b)])


def rays3(par, pix, eye, diff=False):
    """Exact half-line in physical space, expressed through its L,R,V factor.

    On a ray the axis depth is t*Z. For the left camera the local offset is
    (t*x, t*x+d*(t-1), t*y), where x,y are offsets from the left peak.
    The other camera has an extra +d in its first component and +d in the
    second component. Differentiate the objective at the minimizing t.
    """
    u, v, d, _, _, _, kl, kr, rho = par
    sl, sr, sv = np.exp(par[3:6])
    x, y = pix[:, 0]-u, pix[:, 1]-v
    l, r = (x-kl*y)/sl, (x-kr*y+d)/sr
    z = y/sv
    eye = np.asarray(eye, float)
    cl, cr = eye*d/sl, (eye-1)*d/sr
    det = 1-rho**2
    a, b = l-rho*r, r-rho*l
    t = np.maximum(0., -(cl*a+cr*b)/(l*a+r*b+det*z*z))
    left, right, vert = t*l+cl, t*r+cr, t*z
    dl, dr = (left-rho*right)/det, (right-rho*left)/det
    q = left*dl+right*dr+vert**2
    g = np.exp(-.5*q)
    if not diff:
        return g
    fl, fr = dl/sl, dr/sr
    j = np.column_stack((t*(fl+fr), t*(vert/sv-kl*fl-kr*fr),
                         -(eye*fl+(t+eye-1)*fr), dl*left, dr*right, vert**2,
                         fl*t*y, fr*t*y, dl*dr))
    return g, g[:, None]*j


def screen(par, pix, eye, kind="screen"):
    """2-D image-only competitor, using the rational profile or its truncation."""
    u, v, d, _, _, _, kl, kr, rho = par
    a, b, s = np.exp(2*par[3:6])
    x, y = pix[:, 0]-u+eye*d, pix[:, 1]-v
    l, r = x-kl*y, x-kr*y
    p = np.where(eye == 0, l*l/a, r*r/b)+y*y/s
    if kind == "ewa":
        return np.exp(-.5*p)
    h = rho*np.sqrt(a*b)
    c = 1+np.where(eye == 0, r-h*l/a, h*r/b-l)/d
    eta = np.where(eye == 0, b, a)*(1-rho**2)/d**2
    if kind == "odd":
        return np.where(c > 0., np.exp(-.5*p/np.maximum(c*c, 1e-30)), 0.)
    if kind != "screen":
        raise ValueError("unsupported profile")
    return np.exp(-.5*np.where(c > 0., p/(c*c+eta*p), 1/eta))


def ae6(offsets, values):
    """Independent 3+2+1 construction. Coordinates are in the chosen peak frame."""
    e, y = np.asarray(offsets), np.asarray(values)
    if (e.shape != (6, 2) or y.shape != (6,) or not np.isfinite(e).all()
            or not np.isfinite(y).all() or min(y) <= 0 or max(y) >= 1
            or np.any(e[:3, 1] != 0) or np.any(e[3:5, 0] != 0)
            or np.any(e[5] == 0) or not np.all(np.any(e != 0, axis=1))):
        raise ValueError("invalid photometry or stencil")
    r = -.5/np.log(y)
    x = e[:3, 0]
    c, slope, k = np.linalg.solve(np.vander(x, 3, increasing=True), x*x*r[:3])
    if c <= 0:
        raise ValueError("first axis")
    w = k-slope**2/(4*c)
    if w <= 0 or np.min(r-w) <= 0:
        raise ValueError("depth variance")
    t = e[3:5, 1]
    f, m = np.linalg.solve(np.vander(t, 2, increasing=True), np.abs(t)*np.sqrt(r[3:5]-w))
    if f <= 0:
        raise ValueError("second axis")
    h = np.array([slope/(2*c), m/f])
    if min(1+e @ h) <= 0:
        raise ValueError("interior branch")
    u, v = e[5]
    cross = ((1+e[5] @ h)**2/(r[5]-w)-u*u/c-(v/f)**2)/(2*u*v)
    hess = np.array([[1/c, cross], [cross, 1/f**2]])
    np.linalg.cholesky(hess)
    return hess, h, w


def quadrature(order):
    if order == 1:
        return np.zeros((1, 2)), np.ones(1)
    if order == 2:
        signs = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        return signs/np.sqrt(12.), np.full(4, .25)
    raise ValueError("choose point or two Gauss nodes per axis")


@dataclass
class Observations:
    # all left samples, then all right samples; fixed, equal counts
    pixel: np.ndarray
    eye: np.ndarray
    y: np.ndarray
    noise: float

    def check(self):
        n = self.y.size
        if (self.y.shape != (n,) or self.pixel.shape != (n, 2)
                or self.eye.shape != (n,) or n < 20 or n % 2 or self.noise <= 0
                or not np.array_equal(self.eye, np.repeat([0, 1], n//2))
                or not np.all(np.isfinite(self.pixel)) or not np.isfinite(self.noise)
                or not np.all(np.isfinite(self.y))):
            raise ValueError("invalid two-view window")


def initial(obs):
    estimates = []
    for e in range(2):
        pick = obs.eye == e
        px, values = obs.pixel[pick], obs.y[pick]
        low = np.percentile(values, 15)
        weights = np.maximum(0., values-low-.08*(values.max()-low)-2*obs.noise)
        if weights.sum() < 1e-8:
            raise ValueError("no signal")
        weights /= weights.sum()
        center = weights @ px
        diff = px-center
        c = (diff.T*weights) @ diff + .25*np.eye(2)
        k = c[0, 1]/c[1, 1]
        estimates.append((*center, np.sqrt(np.linalg.det(c)/c[1, 1]),
                          np.sqrt(c[1, 1]), k))
    l, r = estimates
    if l[0]-r[0] <= .1:
        raise ValueError("unresolved baseline")
    return np.array([l[0], .5*(l[1]+r[1]), l[0]-r[0],
                     *np.log([l[2], r[2], .5*(l[3]+r[3])]), l[4], r[4], .5])


class Profile:
    """Profile out each eye's background and gain in linear intensities."""

    def __init__(self, obs, kind, order):
        self.obs, self.kind = obs, kind
        self.offsets, self.weights = quadrature(order)
        self.n = 8 if kind in ("ewa", "thin") else 9
        self.renders = 0
        self.last = None

    def extend(self, p):
        return p if self.n == 9 else np.r_[p, .995]

    def profile(self, z, *, final=False):
        analytic = self.kind in ("ray", "thin")
        if self.last is not None and not final and np.array_equal(z, self.last[0]):
            return self.last[1:]
        par = self.extend(z)
        self.renders += 1
        image = np.zeros_like(self.obs.y, dtype=float)
        grad = np.zeros((len(image), self.n)) if analytic else None
        for delta, weight in zip(self.offsets, self.weights):
            px = self.obs.pixel+delta
            if analytic:
                light, jac = rays3(par, px, self.obs.eye.astype(float), diff=True)
                image += weight*light
                grad += weight*jac[:, :self.n]
            else:
                image += weight*screen(par, px, self.obs.eye, self.kind)
        residual = np.empty_like(image)
        photometry = []
        for eye in (0, 1):
            part = slice(eye*len(image)//2, (eye+1)*len(image)//2)
            y, g = self.obs.y[part], image[part]
            f = g-g.mean()
            norm = f @ f
            if norm < 1e-15:
                raise ValueError("no contrast")
            amp = (f @ (y-y.mean()))/norm
            photometry.append((y.mean()-amp*g.mean(), amp))
            residual[part] = amp*f-(y-y.mean())
            if analytic:
                j = grad[part]
                j -= j.mean(axis=0)
                multiplier = -((amp*f + (0 if final else residual[part])) @ j)/norm
                j[:] = amp*j + f[:, None]*multiplier
        result = residual, grad, np.array(photometry)
        if not final:
            self.last = (z.copy(), *result)
        return result

    def loss(self, p):
        return self.profile(p)[0]

    def derivative(self, p):
        return self.profile(p)[1]


def geometry(cam, par):
    return cam.lift(par[:3], cov3(*np.exp(par[3:6]), *par[6:]))


def readouts(cam, par):
    """Z, physical depth-on-horizontal regression, residual variance, matching slope."""
    m, c = geometry(cam, par)
    slope = np.linalg.solve(c[:2, :2], c[:2, 2])
    return np.r_[m[2], slope, c[2, 2]-slope @ c[:2, 2], 1-par[8]*np.exp(par[4]-par[3])]


def sensitivity(cam, par, jac, noise):
    scales = np.maximum(np.linalg.norm(jac, axis=0), 1e-15)
    _, s, vt = np.linalg.svd(jac/scales, full_matrices=False)
    if s[-1] < 1e-9*s[0]:
        return np.full(5, np.inf)
    eps = 1e-6
    diff = np.stack([(readouts(cam, par+e)-readouts(cam, par-e))/(2*eps)
                     for e in eps*np.eye(9)[:len(s)]], axis=1)
    influence = ((diff/scales) @ vt.T)/s
    return np.linalg.norm(influence, axis=1)*noise


def estimate(cam, obs, kind="ray", order=2, limit=32):
    """One isolated patch. Candidate and three independent permission flags.

    The flags are conditional linear sensitivity checks, not certificates.
    Callers must not treat a rejected component as an observation.
    """
    from scipy.optimize import least_squares
    obs.check()
    model = Profile(obs, kind, order)
    guess = initial(obs)
    domain = np.r_[np.full(2, 12.), guess[2]*.6]
    lo = np.r_[guess[:3]-domain, np.full(3, np.log(.20)), -3., -3., -.99999]
    hi = np.r_[guess[:3]+domain, np.full(3, np.log(60.)), 3., 3., .99999]
    z0 = np.clip(guess, lo+.00001, hi-.00001)
    analytic = kind in ("ray", "thin")
    fit = least_squares(model.loss, z0[:model.n], bounds=(lo[:model.n], hi[:model.n]),
                        max_nfev=limit, jac=model.derivative if analytic else "2-point",
                        xtol=1e-9, ftol=1e-10, gtol=1e-9, x_scale="jac")
    par = model.extend(fit.x)
    res, j, light = model.profile(fit.x, final=True)
    # Compare local sensitivity at the physical model only for the primary arm.
    se = sensitivity(cam, par, j, obs.noise) if kind == "ray" else np.full(5, np.inf)
    xyz, cov = geometry(cam, par)
    read = readouts(cam, par)
    chi = (res @ res)/(obs.noise**2*(len(res)-model.n-4))
    interior = bool(np.all(fit.x-lo[:model.n] > 1e-5) and
                    np.all(hi[:model.n]-fit.x > 1e-5))
    clear = bool(fit.success and interior and chi < 2. and np.all(light[:, 1] > 0))
    return dict(par=par, xyz=xyz, cov=cov, pred=obs.y+res, light=light,
                converged=bool(fit.success), interior=interior, chi=float(chi),
                calls=model.renders, steps=fit.nfev, se=se, read=read,
                center=bool(clear and se[0] < .02*read[0]),
                slope=bool(clear and np.linalg.norm(se[1:3]) < .15),
                depth=bool(clear and se[3] < .25*read[3]),
                match=bool(clear and se[4] < .02))


def separate(cam, obs):
    """Independent odd profile in each view, then an inverse-variance crossing."""
    from scipy.linalg import block_diag
    from scipy.optimize import least_squares

    obs.check()
    p = initial(obs)
    offsets, w = quadrature(2)
    fits, uncertainties, light = [], [], []
    calls = steps = 0
    success = True
    total = 0.
    per_view, back = [], 0
    for view in (0, 1):
        ix = obs.eye == view
        pts, y = obs.pixel[ix], obs.y[ix]
        z = np.array([p[0]-view*p[2], p[1], p[3+view], p[5], p[6+view], 0., 0.])
        lo = np.r_[z[:2]-12., np.log([.2, .2]), -3., -.2, -.2]
        hi = np.r_[z[:2]+12., np.log([60., 60.]), 3., .2, .2]
        z = np.clip(z, lo+.00001, hi-.00001)

        def loss(t, extra=False):
            nonlocal calls
            calls += 1
            u, v, ls, lv, k = t[:5]
            s2, v2 = np.exp(-2*ls), np.exp(-2*lv)
            profile = np.zeros_like(y)
            for xy, weight in zip(offsets, w):
                x = pts[:, 0]+xy[0]-u
                dy = pts[:, 1]+xy[1]-v
                q = s2*(x-k*dy)**2+v2*dy**2
                den = 1. if len(t) == 5 else (1.+x*t[5]+dy*t[6])**2+1e-12
                profile += weight*np.exp(-.5*q/den)
            gap = profile-profile.mean()
            amp = (gap @ (y-y.mean()))/max(gap @ gap, 1e-25)
            b = y.mean()-amp*profile.mean()
            residual = amp*profile+b-y
            return (residual, (b, amp)) if extra else residual

        start = least_squares(loss, z[:5], bounds=(lo[:5], hi[:5]), max_nfev=8, x_scale="jac")
        end = least_squares(loss, np.r_[start.x, 0., 0.], bounds=(lo, hi),
                            max_nfev=15, x_scale="jac")
        residual, coeff = loss(end.x, True)
        light.append(coeff)
        total += residual @ residual
        success &= bool(end.success and min(end.x-lo) > 1e-5 and min(hi-end.x) > 1e-5)
        steps += start.nfev+end.nfev
        per_view.append(residual @ residual/(obs.noise**2*(len(y)-9)))
        for delta in offsets:
            back += np.count_nonzero(1+(pts+delta-end.x[:2]) @ end.x[5:] <= 0.)
        fits.append(end.x)
        scale = np.maximum(np.linalg.norm(end.jac, axis=0), 1e-15)
        _, sv, vt = np.linalg.svd(end.jac/scale, full_matrices=False)
        if sv[-1] < 1e-9*sv[0] or sv[0] < 1e-15:
            success = False
        influence = (vt.T/np.maximum(sv, 1e-12))/scale[:, None]*obs.noise
        uncertainties.append(influence @ influence.T)

    left, right = fits
    cov = block_diag(*uncertainties)
    d = left[0]-right[0]
    if d <= 0:
        raise ValueError("nonpositive disparity")
    a, b = np.exp(2*np.array([left[2], right[2]]))
    gl, gr = a*(1-d*left[5]), b*(1+d*right[5])
    dd = np.eye(14)[0]-np.eye(14)[7]
    jl, jr = -a*left[5]*dd, b*right[5]*dd
    jl[2], jl[5], jr[9], jr[12] = 2*gl, -a*d, 2*gr, b*d

    def var(j):
        return max(float(j @ cov @ j), 1e-30)

    vl, vr = var(jl), var(jr)
    weight = vr/(vl+vr)
    raw = (weight*gl+(1-weight)*gr)/np.sqrt(a*b)
    jt = (weight*jl+(1-weight)*jr)/np.sqrt(a*b)
    jt[[2, 9]] -= raw
    sd = np.sqrt(var(jt))
    z = abs(gl-gr)/np.sqrt(vl+vr)
    zcorr = abs(gl-gr)/np.sqrt(var(jl-jr))
    chi = total/(obs.noise**2*(len(obs.y)-18))
    rho = np.clip(raw, -.999, .999)
    par = np.array([left[0], .5*(left[1]+right[1]), d, left[2], right[2],
                    .5*(left[3]+right[3]), left[4], right[4], rho])
    xyz, c = geometry(cam, par)
    gate1 = (np.sqrt(var(dd))/d < .02 and 2*np.sqrt(max(cov[2, 2], cov[9, 9])) < .05
             and abs(left[1]-right[1]) < .3)
    pooled = gate1 and sd < .1 and z < 2.5 and chi < 2.
    clipped = pooled and rho+2*sd < .95 and abs(rho)*sd/(1-rho**2) < .20
    gate2 = gate1 and sd < .1 and z < 2.5 and max(per_view) < 2.
    gate3 = (gate2 and abs(raw) < 1 and raw+2*sd < .95 and abs(raw)*sd/(1-raw**2) < .20)
    clear = success and abs(raw) <= .999 and min(coef[1] for coef in light) > 0
    return dict(par=par, xyz=xyz, cov=c, light=np.array(light), converged=success,
                interior=bool(abs(raw) < 1), steps=steps, calls=calls, read=readouts(cam, par),
                chi=chi, raw=raw, sd=sd, z=z, zcorr=zcorr, gate1=bool(gate1), gate2=bool(gate2),
                chi_max=max(per_view), back=back/(len(obs.y)*len(w)), clipped=bool(clipped),
                gate3=bool(gate3), center=bool(gate1 and clear), depth=bool(gate3 and clear))


def pack(cam, fit, status, order=2):
    """Serialize one consistent *candidate*. No claim that albedo is measured.

    alpha=1 fixes a scale convention. gray stores a common reference peak.
    Each eye separately retains its fitted background and peak gain, so the
    two affine appearance estimates can be reconstructed without a truth file.
    """
    from io import BytesIO
    light = np.asarray(fit["light"])
    peak = light.sum(axis=1)
    if not np.all(light[:, 1] > 0) or not np.all(np.isfinite(peak)) or min(peak) <= 0:
        raise ValueError("invalid contrast")
    gray = float(np.clip(peak.mean(), 1e-8, 1.))
    state = one_state(fit["xyz"], fit["cov"], 1., gray)
    stream = BytesIO()
    np.savez(stream, **state, bg=light[:, 0], gain=peak/gray, status=np.array(status),
             f=np.array(cam.f), baseline=np.array(cam.baseline), nodes=np.array(order))
    return stream.getvalue()


def unpack(payload):
    """Read standard field keys via field.read, appearance convention separately."""
    from io import BytesIO
    state = field.read(BytesIO(payload))
    if len(state["id"]) != 1:
        raise ValueError("one ellipsoid per isolated patch")
    with np.load(BytesIO(payload), allow_pickle=False) as raw:
        camera = Camera(float(raw["f"]), float(raw["baseline"]))
        bg = raw["bg"]
        light = np.stack((bg, state["alpha"][0]*(raw["gain"]*state["gray"][0]-bg)), axis=1)
        return camera, state, light, str(raw["status"]), int(raw["nodes"])


def reread(payload, obs):
    """Render using the reloaded physical peak even for a tangent fallback."""
    cam, state, light, status, order = unpack(payload)
    cov = field.covariance(state["quat"], state["scale"])[0]
    offsets, weights = quadrature(order)
    photo = np.zeros_like(obs.y, dtype=float)
    for offset, w in zip(offsets, weights):
        photo += w*ray_value(cam, state["xyz"][0], cov, obs.pixel+offset, obs.eye)
    coeff = light[obs.eye.astype(int)]
    return state, status, coeff[:, 0]+coeff[:, 1]*photo


def choose(obs, full, fixed, tangent):
    """Conditional whole-field choice. Keep the prior explicitly labelled."""
    gain = ((fixed["chi"]*(len(obs.y)-12))-(full["chi"]*(len(obs.y)-13)))
    gates = all(full[q] for q in ("center", "slope", "match", "depth"))
    if gates and gain > 9 and fixed["converged"]:
        return full, "MEASURED_CANDIDATE"
    return tangent, "TANGENT_PRIOR"


def reconstruct(cam, obs):
    """Initialization from calibrated, isolated, equally sized patches only."""
    full = estimate(cam, obs, "ray")
    fixed = estimate(cam, obs, "thin")
    tangent = estimate(cam, obs, "ewa")
    fit, status = choose(obs, full, fixed, tangent)
    payload = pack(cam, fit, status)
    state, tag, photo = reread(payload, obs)
    if tag != status or not np.isfinite(photo).all():
        raise ArithmeticError("reload failure")
    return payload, state, photo


def limited(cam, obs, tangent, symmetric=False):
    """Six free parameters conditional on two specified screen relations."""
    from scipy.optimize import least_squares
    model = Profile(obs, "thin", 2)
    start = initial(obs)
    base = tangent["par"]
    fixed = np.zeros(8)
    if not symmetric:
        fixed[[4, 7]] = base[[4, 7]]-base[[3, 6]]
    matrix = np.eye(6)[[0, 1, 2, 3, 3, 4, 5, 5]]
    spread = np.r_[12., 12., start[2]*.6]
    low = np.r_[start[:3]-spread, np.log(.2)-min(fixed[4], 0.),
                np.log(.2), -3.-min(fixed[7], 0.)]
    high = np.r_[start[:3]+spread, np.log(60.)-max(fixed[4], 0.),
                 np.log(60.), 3.-max(fixed[7], 0.)]
    z = np.clip(base[[0, 1, 2, 3, 5, 6]], low, high)
    if np.any(high <= low):
        raise ValueError("empty conditional domain")
    fit = least_squares(lambda t: model.loss(fixed+matrix @ t), z,
                        jac=lambda t: model.derivative(fixed+matrix @ t) @ matrix,
                        bounds=(low, high), max_nfev=32,
                        xtol=1e-9, ftol=1e-10, gtol=1e-9, x_scale="jac")
    x = fixed+matrix @ fit.x
    par = model.extend(x)
    res, _, light = model.profile(x, final=True)
    center, cov = geometry(cam, par)
    return dict(par=par, xyz=center, cov=cov, light=light, converged=bool(fit.success),
                chi=res @ res/(obs.noise**2*(len(res)-10)), pred=obs.y+res, calls=model.renders)


def tier(obs, base, thin, full, split):
    """Select one complete covariance, retaining both stage statistics."""
    n = len(obs.y)
    tests = np.array([base["chi"]*(n-10), thin["chi"]*(n-12), full["chi"]*(n-13)])
    a, b = -np.diff(tests)
    def ok(fit):
        return fit["converged"] and np.all(fit["light"][:, 1] > 0)
    wide = min(np.exp(base["par"][3:5])) >= 1.5
    one = (wide and a > 18 and split["z"] < 2.5 and thin["chi"] < 1.5
           and ok(base) and ok(thin) and ok(split))
    free = b > 16 and full["chi"] < 1.5 and ok(full)
    label = 2 if one and free else int(one)
    return (base, thin, full)[label], label, float(a), float(b), bool(free)
