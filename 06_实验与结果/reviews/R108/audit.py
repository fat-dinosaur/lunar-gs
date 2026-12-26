"""R108 independent E025 receipt check. No estimator, generator, SciPy or truth import."""
from functools import lru_cache
from math import erfc, exp, sqrt

import numpy as np

N = 65
SIGMA = (.85, 1.35, 2.15, 3.8, 7.5)
MAP_ATOL, WEIGHT_ATOL, LB_ATOL = 1e-9, 1e-8, 1e-10
CUT, Z = 1e-8, 3.5
FIXED = ("raw", "plane", "global", "gs_fine", "gs_coarse", "wiener")
UPDATED = ("reuse", "untaxed", "single", "paired", "guard", "tent", "calibrated", "control")


def _check(ok, why):
    if not ok:
        raise ValueError("R108: "+why)


def _array(a, label):
    _check(type(a) is np.ndarray and a.dtype == np.dtype("<f8") and a.shape == (N, N)
           and np.isfinite(a).all() and np.max(np.abs(a)) < 1e4, label+" expected finite 65x65 float64")


def _keys(obj, names, label):
    _check(type(obj) is dict and set(obj) == set(names), label+" keys")


def _numbers(values, n, label):
    _check(type(values) is list and len(values) == n
           and all(type(v) in (float, int) and abs(v) < 1e100 for v in values), label+" vector")
    return np.array(values, dtype=float)


def _error(a, b, atol, label):
    err = float(np.max(np.abs(a-b)))
    _check(err <= atol, f"{label} max error {err:.8g}")
    return err


# Remove the full affine span by QR. Only complete boxes have a row in _box.
_r, _c = np.indices((N, N), dtype=float)-32
_basis = np.linalg.qr(np.column_stack((1.5*_r.ravel(), 1.5*_c.ravel(), np.ones(N*N))))[0]
_box = sum(np.eye(63, N, k) for k in range(3))/3
_jump = _box[4:]-_box[:-4]
_F0 = N*N
_F1 = 2*_jump.shape[0]*_box.shape[0]


def project(a):
    x = a.reshape(-1, N*N)
    return (x-((x@_basis)@_basis.T)).reshape(a.shape)


def features(a):
    """Flattened projected elevations and all complete chord differences in m."""
    p = project(a)
    shape = (*p.shape[:-2], -1)
    v, h = _jump@p@_box.T, _box@p@_jump.T
    return p.reshape(shape), np.concatenate((v.reshape(shape), h.reshape(shape)), axis=-1)


def losses(errors):
    """Error maps in metres, last output axis height and chord MSE."""
    return np.stack([np.mean(v*v, axis=-1) for v in features(errors)], axis=-1)


def dual(a):
    p = project(a)
    x, y = _jump.T@_jump, _box.T@_box
    return np.stack((p/_F0, project(x@p@y + y@p@x)/_F1))


def _cycle(taps):
    lag = abs(_r-_c).astype(int)
    return np.asarray(taps)[np.minimum(np.minimum(lag, N-lag), len(taps)-1)]


_K = _cycle([16., 6., 1., 0.])
_K2 = _cycle([330., 204., 68., 12., 1., 0.])
_a0 = .65/330
_a1 = .975/sqrt(330*201670)
_transport = np.linalg.solve(_K, _K2@_K2)
_check(np.array_equal(_K@_K, _K2), "stress stencil")


def nominal(a):
    return _a0*(_K@a@_K)


def pressure(a):
    return _a1*(_K@a@_K2)


def corrected(a):
    """Action of Sigma_1 L_0^{-T}."""
    return (_a1**2/_a0)*(_K@a@_transport)


# Real orthonormal modes: DC then cosine and sine for each positive frequency.
_freq = np.repeat(np.arange(33), [1]+[2]*32)
_angles = 2*np.pi*np.outer(_freq, np.arange(N))/N
_R = np.cos(_angles)*sqrt(2/N)
_R[0] = 1/sqrt(N)
_R[2::2] = np.sin(_angles[2::2])*sqrt(2/N)
_eig = np.diag(_R@_K@_R.T)
_ratio = ((_a1/_a0)*_eig)**2
_low = (_freq[:, None] >= 20) & (1 <= _freq) & (_freq <= 10)
_high = (_freq[:, None] >= 1) & (_freq >= 21)
_check((_low.sum(), _high.sum()) == (520, 1536) and np.min(_eig) > 0
       and np.all(_ratio[(_freq >= 1) & (_freq <= 10)] > 1)
       and np.all(_ratio[_freq >= 21] < 1), "frequency masks")
_error(_R@_R.T, np.eye(N), 2e-14, "real harmonics")
_error(_R@_K@_R.T, np.diag(_eig), 4e-13, "noise spectrum")
TAIL = 4*2*2*10*erfc(Z/sqrt(2))/2+8*exp(-7.)
_check(TAIL < .05, "group budget")


def calibration(y):
    """Two monotone necessary inequalities on 129 grid points."""
    power = ((_R@y@_R.T)/(_a0*np.outer(_eig, _eig)))**2
    grid = np.arange(129)/128
    scaled = (1-grid[:, None])+grid[:, None]*_ratio
    left, right = 0, 128
    for mask in (_low, _high):
        df = int(mask.sum())
        score = (power*mask).sum(axis=0)
        energy = np.sum(score[None, :]/scaled, axis=1)
        ok = np.flatnonzero(energy >= df-2*sqrt(7*df)-1e-9)
        if not ok.size:
            return (0., 1.)
        left = max(left, int(ok[0])-1)
        right = min(right, int(ok[-1])+1)
    return (left/128, right/128) if left <= right else (0., 1.)


def _neighbors(x):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, 3), (7, 7)).reshape(-1, 49)


_design = np.column_stack((np.ones(49), 1.5*(np.indices((7, 7)).reshape(2, -1).T-3)))


def plane(y):
    """Three rounds of centered normal equations with zero weights outside the image."""
    obs = _neighbors(y)
    weight = np.ones_like(y)
    for stage in range(3):
        w = _neighbors(weight)
        gram = _design.T@(w[:, :, None]*_design)
        rhs = (obs*w)@_design
        fit = np.linalg.solve(gram, rhs[..., None])[:, 0, 0].reshape(N, N)
        if stage != 2:
            r = y-fit
            mad = np.median(abs(r-np.median(r)))
            cut = 1.5*max(.05, 1.4826*mad)
            weight = cut/np.maximum(cut, abs(r))
    return fit


def tent_radius(sigma):
    """Solve the moment equation on each linear piece without bisection."""
    x = np.arange(1, 65, dtype=float)
    w = np.exp(-(x/sigma)**2/2)
    target = (2*w@np.square(x))/(1+2*w.sum())
    for j in range(1, 64):
        s1, s2 = j*(j+1), j*(j+1)*(2*j+1)/3
        s3 = s1*s1/2
        denom = s2-(2*j+1)*target
        if denom != 0:
            r = (s3-s1*target)/denom
            if j <= r <= j+1:
                return r
    raise ValueError("R108: no tent moment solution")


@lru_cache(None)
def kernel(sigma, kind):
    _check(kind in ("gauss", "tent"), "kernel family")
    r = tent_radius(sigma) if kind == "tent" else None
    mat = np.empty((N, N))
    for i in range(N):
        d = np.arange(N)-i
        k = np.exp(-(d/sigma)**2/2) if r is None else np.maximum(r-abs(d), 0.)
        design = np.stack((np.ones(N), d))
        moment = (k*design)@design.T
        mat[i] = np.linalg.solve(moment, np.array([1., 0.]))@(k*design)
    _error(mat@np.ones(N), np.ones(N), 3e-14, "partition of unity")
    _error(mat@np.arange(N), np.arange(N), 2e-12, "linear precision")
    mat.setflags(write=False)
    return mat


def directions(y, baseline, kinds=("gauss", "tent")):
    return np.array([h@y@h.T-baseline for kind in kinds for h in (kernel(s, kind) for s in SIGMA)])


# DCT-II and diagonal of the original (unprojected) nominal noise covariance.
_cos = np.cos((np.pi/N)*np.outer(np.arange(N), np.arange(N)+.5))*sqrt(2/N)
_cos[0] = 1/sqrt(N)
_diag = np.sum((_cos@_K)**2, axis=1)
_DCT_VAR = _a0**2*np.outer(_diag, _diag)


def wiener(y):
    residual = project(y)
    c = _cos@residual@_cos.T
    radial = np.add.outer(np.arange(N)**2, np.arange(N)**2)
    bins = np.searchsorted(np.square([1, 3, 5, 8, 12, 18, 27, 40, 60]), radial, side="right")
    energies = np.bincount(bins.ravel(), weights=c.ravel()**2-_DCT_VAR.ravel())
    a = np.maximum(energies/np.bincount(bins.ravel()), 0.)
    a[0] = 0.
    signal = a[bins]
    return y-residual+_cos.T@(c*signal/(signal+_DCT_VAR))@_cos


def _variances(mode_power, theta):
    # W_theta diagonal w. Conditional noise has spectrum w(1+w) after whitening.
    t = np.asarray(theta, dtype=float).reshape(-1, 1)
    w = (1-t)+t*_ratio
    return np.einsum("...i,ti->t...", mode_power, w*(1+w))


def corners(scores, power, bounds):
    """Two losses x ten columns. Both signs always use the same endpoint."""
    grid = np.linspace(*bounds, 33)
    variance = _variances(power, grid)
    anchor = np.maximum(1.e-30, variance[1::2])
    radius = np.sqrt(anchor)
    candidates = []
    for side in (0, 2):
        idx = 2*np.arange(16)+side
        t = grid[idx, None, None, None]
        fit = scores[0]*(1-t)+scores[1]*t
        upper = .5*(radius+variance[idx]/radius)
        candidates.append(np.mean(fit-Z*upper, axis=2))
    return np.stack(candidates, axis=1)


def split(y, zeta, b):
    w = nominal(zeta)
    copies = (y+w, y-w)
    d = np.stack([directions(t, plane(t)) for t in copies])
    h = dual(d)
    power = np.sum((nominal(h)@_R.T)**2, axis=-2)
    v = y-b
    scores = [np.einsum("mskij,sij->msk", h, np.stack((v-a, v+a))) for a in (w, corrected(zeta))]
    nominal_half = scores[0]-Z*np.sqrt(_variances(power, [0])[0])
    window = calibration(y)
    whole, part = (corners(scores, power, span).min(axis=(0, 1)) for span in ((0., 1.), window))
    restricted = np.maximum(whole, part)
    pair = nominal_half.mean(axis=1)
    _check(np.all(whole <= pair+1.e-12), "nominal omitted")
    return d, nominal_half[:, 0], scores[0].mean(axis=1), pair, whole, restricted


def _rays():
    e = np.eye(5)
    yield from e
    for j in range(1, 5):
        for i in range(j):
            for k in range(1, 8):
                yield e[i]*(1-k/8)+e[j]*(k/8)


_RAYS = np.array(list(_rays()))
_check(len(np.unique(_RAYS, axis=0)) == 75, "ray count")


def optimum(d, scores):
    """Solve the two-quadratic maximin independently on every allowed ray."""
    u, v = features(d)
    gram = np.stack((u@u.T/_F0, v@v.T/_F1))
    candidates = []
    for i, ray in enumerate(_RAYS):
        a, b = 2*scores@ray
        f, g = np.maximum(0., (gram@ray)@ray)
        # The origin is the fallback. Ties follow boundary/crossing/vertex then ray.
        points = [(0, 1.)]
        if f != g:
            points.append((1, (a-b)/(f-g)))
        if f > 0:
            points.append((2, a/(2*f)))
        if g > 0:
            points.append((3, b/(2*g)))
        for kind, t in points:
            if 0 < t <= 1:
                q = t*min(a-f*t, b-g*t)
                candidates.append((float(q), -kind, -i, float(t)))
    value, kind, ray, step = max(candidates)
    best = max(0., value)
    weights = step*_RAYS[-ray] if best >= CUT else np.zeros(5)
    gap = max(0., best-max([0.]+[x[0] for x in candidates if x[2] != ray]))
    return weights, best, gap, ("boundary", "cross", "height", "chord")[-kind]


def _check_choice(name, d, scores, b, output, note, reported_plane):
    _keys(note, ("weights", "lb"), name)
    w = _numbers(note["weights"], 5, name+" weights")
    lb = _numbers(note["lb"], 2, name+" lb")
    mass = float(sum(w))
    active = np.flatnonzero(w)
    _check(w.min() >= 0 and mass <= 1.+1.e-12 and len(active) <= 2, name+" infeasible weights")
    if active.size:
        _check(np.min(np.max(abs(_RAYS-w/mass), axis=1)) < 2.e-14, name+" off grid")
        _check(lb.min() >= CUT-1e-14, name+" below cutoff")
    else:
        _check(not lb.any() and np.array_equal(output, reported_plane), name+" nonzero stopped receipt")
    best_w, value, gap, corner = optimum(d, scores)
    _check(bool(active.size) == bool(best_w.any()), name+" wrong stop decision")
    _check(np.array_equal(active, np.flatnonzero(best_w)), name+" selected support")
    ew = _error(w, best_w, WEIGHT_ATOL, name+" weights")
    # Check both the claimed mixture and the independently selected optimum.
    em = el = 0.
    for alpha in (w, best_w):
        step = np.einsum("i,ijk->jk", alpha, d)
        em = max(em, _error(output, b+step, MAP_ATOL, name+" height"))
        expected = 2*scores@alpha-losses(step)
        el = max(el, _error(lb, expected, LB_ATOL, name+" gain"))
    if active.size:
        _error(lb.min(), value, LB_ATOL, name+" objective")
    return dict(map_error=em, weight_error=ew, lb_error=el, optimum=value, gap=gap,
                corner=corner if active.size else "stop")


def inspect(y, zeta, outputs, notes):
    """Like verify, returning comparison diagnostics for the development audit."""
    _array(y, "y")
    _array(zeta, "zeta")
    _keys(outputs, FIXED+UPDATED, "outputs")
    _keys(notes, UPDATED, "notes")
    for name, a in outputs.items():
        _array(a, name)
    _check(y.tobytes() == outputs["raw"].tobytes(), "raw mismatch")
    b = plane(y)
    full = directions(y, b, ("gauss",))
    fixed = {"raw": y, "plane": b, "global": y-project(y),
             "gs_fine": b+full[1], "gs_coarse": b+full[3], "wiener": wiener(y)}
    errors = {n: _error(outputs[n], a, MAP_ATOL, n) for n, a in fixed.items()}
    d, single, raw, paired, worst, tight = split(y, zeta, b)
    pair = .5*(d[0]+d[1])
    reuse = np.einsum("mkij,ij->mk", dual(full), y-b)
    bank = {
        "reuse": (full, reuse),
        "untaxed": (pair[:5], raw[:, :5]),
        "single": (d[0, :5], single[:, :5]),
        "paired": (pair[:5], paired[:, :5]),
        "guard": (pair[:5], worst[:, :5]),
        "tent": (pair[5:], worst[:, 5:]),
        "calibrated": (pair[:5], tight[:, :5]),
        "control": (pair[5:], tight[:, 5:]),
    }
    choices = {n: _check_choice(n, *bank[n], b, outputs[n], notes[n], outputs["plane"]) for n in UPDATED}
    return dict(window=calibration(y), fixed=errors, choices=choices)


def verify(y, zeta, outputs, notes):
    """Verify one raw E025 return pair. Raise on mismatch, return True on success."""
    inspect(y, zeta, outputs, notes)
    return True
