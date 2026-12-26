"""从封存中间量直接恢复掩膜，双精度 NumPy 路径。"""
import numpy as np
from scipy.ndimage import map_coordinates
from identity import METHODS, require, encode

Y, X = np.indices((97, 97))
E, S = (X-48)*2., (Y-48)*2.

GRID = np.stack((X, Y), axis=-1)
CENTER = (48, 48)


def same(a, b, name):
    require(np.array_equal(a, b), (name, int(np.count_nonzero(a != b))))


def plane_and_filter(a, h):
    z, p, gap = a["raw"]-h, a["peak"], a["gap"]
    fit = np.isfinite(z) & (p >= .45) & (gap >= .05) & (np.hypot(E, S) <= 90.)
    require(fit.sum() >= 500, "plane support")
    design = np.column_stack([np.ones(fit.sum()), E[fit], S[fit]])
    obs = z[fit]
    pars = np.array([np.median(obs), 0., 0.])
    for _ in range(8):
        r = obs-design@pars
        ratio = r/max(2., 2.9652*np.median(abs(r)))
        w = p[fit]*np.sqrt(np.clip(gap[fit]*5, 0, 1)/(1+ratio**2))
        pars = np.linalg.lstsq(design*w[:, None], obs*w, rcond=None)[0]
    plane = pars[0]+pars[1]*E+pars[2]*S
    difference = max(abs(pars-a["plane_offset_es"]).max(), abs((plane+h)-a["plane"]).max())
    require(difference < 1.e-9 and np.linalg.norm(pars[1:]) <= .8, "plane reconstruction")
    residual = z-plane
    good = np.isfinite(residual) & (p >= .32) & (gap >= .025) & (abs(residual) <= 59)
    mode = "constant"
    def neighbors(q):
        pad = np.pad(q, 2, mode=mode)
        return np.stack([pad[i:i+97, j:j+97] for i in range(5) for j in range(5)])
    valid = neighbors(good)
    n = valid.sum(0)
    values = neighbors(np.where(good, residual, 0.))
    ordered = np.sort(np.where(valid, values, np.inf), axis=0)
    median = (ordered[(n-1)//2, Y, X]+ordered[n//2, Y, X])/2
    keep = good & (n >= 16) & (abs(residual-median) <= 5)
    init = np.where(keep, residual, np.nan)
    require(np.allclose(init, a["residual_init_m"], atol=1e-9, rtol=0, equal_nan=True)
            and np.allclose(init+plane+h, a["stereo"], atol=1e-9, rtol=0, equal_nan=True), "initial")
    return dict(fit=int(fit.sum()), plane_max_delta_m=float(difference), candidates=int(good.sum()),
                low_neighbors=int((good & (n < 16)).sum()), outliers=int((good & (n >= 16) & ~keep).sum()))


def orientation(uv):
    """按四个循环有向三角形的有符号面积检查，有限三角形单独生效。"""
    limit = np.array([uv.shape[2]-1, uv.shape[1]-1])
    inside = ((uv >= 0) & (uv <= limit)).all((0, 3))
    corners = [uv[:, :-1, :-1], uv[:, :-1, 1:], uv[:, 1:, 1:], uv[:, 1:, :-1]]
    areas = []
    for i in range(4):
        u = corners[(i+1) % 4]-corners[i]
        v = corners[i-1]-corners[i]
        areas.append(u[..., 0]*v[..., 1]-v[..., 0]*u[..., 1])
    det = np.stack(areas)
    bad = ((det <= 0) & np.isfinite(det)).any((0, 1))
    mask = inside.copy()
    for r, c in np.argwhere(bad):
        mask[r:r+2, c:c+2] = False
    return mask, dict(reversed_cells=int(bad.sum()), incomplete_cells=int(np.isnan(det).any((0, 1)).sum()),
                      min_finite_det=float(np.nanmin(det)) if np.isfinite(det).any() else None, outside=int((~inside & np.isfinite(uv).all((0, 3))).sum()))


def splat(uv, height_px, observed):
    """仅求有效观测上的落点质量与衰减质量。按深度分别累加，忽略灰度。"""
    have = np.isfinite(height_px)
    x, y = uv[have].T
    def axis(q):
        pixel = np.floor(q).astype(int)[:, None]+np.arange(-1, 3)
        d = np.abs(pixel-q[:, None])
        u = np.clip(4-2*d, 0, 1)
        w = np.exp(-(d*d)/.72)*u*u*(3-2*u)
        w /= w.sum(1, keepdims=True)
        w[(pixel < 0) | (pixel >= 97)] = 0
        return pixel.clip(0, 96), w
    xx, wx = axis(x)
    yy, wy = axis(y)
    index = (97*yy[:, :, None]+xx[:, None, :]).reshape(-1, 16)
    mass = (wy[:, :, None]*wx[:, None, :]).reshape(-1, 16)
    measure = mass*observed.ravel()[index]
    depth = (1-height_px[have])/2
    shifted = depth-np.floor(depth.min())
    lo = np.floor(shifted).astype(int)
    f = (shifted-lo)[:, None]
    rays = index+lo[:, None]*9409
    size = (lo.max()+2)*9409
    density = sum(np.bincount((rays+d).ravel(), (mass*w).ravel(), minlength=size)
                  for d, w in [(0, 1-f), (9409, f)]).reshape(-1, 9409)
    transmittance = np.ones(9409)
    factors = []
    for t in density:
        atten = 1.-t/2
        np.divide(-np.expm1(-t), t, where=t >= 1e-4, out=atten)
        factors.append(transmittance*atten)
        transmittance *= np.exp(-t)
    factor = np.concatenate(factors)
    coverage, visible = np.zeros((2, 97, 97))
    coverage[have] = measure.sum(1)
    visible[have] = (measure*((1-f)*factor[rays]+f*factor[rays+9409])).sum(1)
    return coverage, visible


def diagnostics(height_px, a, initial=False):
    have = np.isfinite(height_px)
    slopes = a["slopes"]
    observed = np.isfinite(a["images"])
    uv = GRID+slopes*height_px[None, :, :, None]
    coverage, visible = np.min([splat(q, height_px, obs) for q, obs in zip(uv, observed)], axis=0)
    allowed = have & (coverage >= .9) & (visible >= .18)
    if initial:
        values, support = [], have.copy()
        for q, im, obs in zip(uv, a["images"], observed):
            def sample(data):
                return map_coordinates(data.astype(float), np.nan_to_num(q[..., ::-1].transpose(2, 0, 1)),
                                       order=1, mode="grid-constant")
            weight = sample(obs)
            support &= weight > .999
            values.append(sample(np.nan_to_num(im))/np.maximum(weight, 1e-6))
        if not support.any():
            return support, coverage, visible, uv
        lo, mid, hi = np.quantile(np.array(values)[:, support], [.1, .5, .9], axis=1)
        textured = np.all(hi-lo > 1e-6*np.maximum(abs(mid), 1e-4))
        safe = (np.abs(uv-48)+1.25*np.abs(slopes) <= 47).all((0, 3))
        allowed &= support & safe & textured & (np.linalg.norm(slopes[0]-slopes[1], axis=-1) > 2e-5)
    return allowed, coverage, visible, uv


def recompute(meta, a):
    for field in ("slopes", "plane", "peak", "gap", "plane_offset_es"):
        require(np.isfinite(a[field]).all(), field+" 非有限")
    require((a["gap"] >= 0).all(), "负峰差")
    info = plane_and_filter(a, meta["chosen"]["height_m"])
    init = a["residual_init_m"]
    have = np.isfinite(init)
    require(have.any(), "空初值")
    active, *_ = diagnostics(init/2, a, initial=True)
    same(active, a["fixed"], "fixed")
    common = have.copy()
    counts = dict(fixed=int(active.sum()), stereo=int(have.sum()))
    native = {"plane": np.isfinite(a["plane"])}
    details = {}
    for method in METHODS[1:]:
        z = a[method]
        same(np.isfinite(z), have, method+" support")
        delta = abs(z-a["stereo"])
        require(np.nanmax(delta) <= 2.501 and (delta[have & ~active] == 0).all()
                and np.nanmax(abs(z-a["plane"])) <= 60.00001, "更新约束")
        ok, cov, vis, uv = diagnostics((z-a["plane"])/2, a)
        inside, diag = orientation(uv)
        same(inside, a[method+"_inside"], method+" orientation")
        counts[method+"_inside"] = int(inside.sum())
        native[method] = have & inside
        coverage_diff = None
        if method != "stereo":
            same(active, a[method+"_valid"], method+" valid")
            same(active & ok, a[method+"_usable"], method+" usable")
            saved = a[method+"_coverage"]
            coverage_diff = float(abs(cov-saved).max())
            require(coverage_diff < 1e-5 and ((saved >= 0) & (saved <= 1)).all()
                    and (saved[active & ok] >= .9).all(), method+" 双精度覆盖")
            native[method] &= active & ok
            counts[method] = int((active & ok).sum())
        common &= native[method]
        details[method] = dict(**diag, active_outside=int((active & ~inside).sum()),
                               coverage_delta=coverage_diff, max_change_m=float(np.nanmax(delta)),
                               min_coverage=float(cov[active].min()) if active.any() else None,
                               min_visibility=float(vis[active].min()) if active.any() else None)
    same(common, a["common"], "common")
    counts["common"] = int(common.sum())
    require(encode(counts) == encode(meta["counts"]), "逐方法域格数")
    return native, dict(initial=info, counts=counts, diagnostics=details)
