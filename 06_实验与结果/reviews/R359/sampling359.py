"""Optional independent, reference-free replay of rectified horizontal, linear sampling blocks."""
import numpy as np


def need(ok, why):
    if not ok:
        raise ValueError(why)


def audit_samples(*, left, right, valid_left, valid_right, centers_xy, offsets_xy, d_px,
                  gradients, samples, policy="common", atol=0.):
    """Check a frozen block of N candidate rows with K integer left offsets.

    Each arm supplies (N,2) disparity gradients and (N,K,2) observed intensities.
    Every rejected tap must contain two NaNs. No ROI or depth reference is allowed.
    """
    arms = ("field", "depth", "zero", "ablation")
    need(set(gradients) == set(samples) == set(arms), "sampling arms")
    need(policy in ("common", "native") and np.isscalar(atol) and
         np.isfinite(atol) and atol >= 0, "policy or tolerance")
    need(type(left) is np.ndarray and left.ndim == 2 and min(left.shape)>0, "image")
    h, w = left.shape
    for im, valid in ((left, valid_left), (right, valid_right)):
        need(type(im) is np.ndarray and im.shape==(h,w) and im.dtype.kind in "iuf", "grey image")
        need(type(valid) is np.ndarray and valid.shape==(h,w) and valid.dtype==bool, "image mask")
        need(np.isfinite(im[valid]).all(), "valid intensities")
    for loc in (centers_xy, offsets_xy):
        need(type(loc) is np.ndarray and loc.dtype.kind=="i" and loc.ndim==2
             and len(loc)>0 and loc.shape[1]==2, "integer coordinates")
        need(((loc>=-max(h,w)) & (loc<=max(h,w))).all(), "outsize offset")
    n, k = len(centers_xy), len(offsets_xy)
    need(((centers_xy>=0) & (centers_xy<[w,h])).all(), "center outside left")
    need(type(d_px) is np.ndarray and d_px.shape==(n,) and d_px.dtype.kind=="f"
         and np.isfinite(d_px).all() and (d_px>0.).all(), "positive disparity hypotheses")
    dx,dy = offsets_xy.astype(np.int64).T
    u,v = centers_xy.astype(np.int64).T
    x,y = u[:,None]+dx, v[:,None]+dy
    inside = (x>=0) & (x<w) & (y>=0) & (y<h)
    iy = np.where(inside, y, 0)
    ix = np.where(inside, x, 0)
    available = inside & valid_left[iy,ix]
    raw = {}
    common, union = available.copy(), np.zeros_like(available)
    for key in arms:
        grad = gradients[key]
        need(type(grad) is np.ndarray and grad.shape==(n,2) and grad.dtype.kind=="f"
             and np.isfinite(grad).all(), "gradient")
        if key=="zero":
            need((grad==0.).all(), "nonzero zero-control")
        gx,gy = grad.astype(float).T
        xr = x-d_px.astype(float)[:,None]-gx[:,None]*dx-gy[:,None]*dy
        in_view = available & (xr>=0.) & (xr<=w-1)
        safe = np.where(in_view,xr,0.)
        x0 = np.floor(safe).astype(np.int64)
        x1 = np.ceil(safe).astype(np.int64)  # exact integer uses one tap only
        keep = in_view & valid_right[iy,x0] & valid_right[iy,x1]
        raw[key] = (keep,x0,x1,safe-x0)
        common &= keep
        union |= keep
    for key,(keep,x0,x1,t) in raw.items():
        take = common if policy=="common" else keep
        z = samples[key]
        need(type(z) is np.ndarray and z.dtype.kind=="f" and z.shape==(n,k,2), "tap shape")
        need(np.isnan(z[~take]).all() and np.isfinite(z[take]).all(), "tap support differs: "+key)
        yy = iy[take]
        r0 = right[yy,x0[take]].astype(float)
        r1 = right[yy,x1[take]].astype(float)
        expected = np.column_stack([left[yy,ix[take]],(1.-t[take])*r0+t[take]*r1])
        need(np.allclose(z[take],expected,atol=atol,rtol=0.), "tap value differs: "+key)
    return dict(rows=n, offsets=k, policy=policy, common_taps=int(common.sum()),
                unequal_native_taps=int((union & ~common).sum()),
                no_shared_tap_rows=int((~common.any(1)).sum()),
                native_taps={a:int(raw[a][0].sum()) for a in arms})
