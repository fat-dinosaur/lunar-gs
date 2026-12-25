"""Appearance-only matching of unrectified, similarly oriented narrow strips."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import sys

if "numpy" not in sys.modules:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "OMP_THREAD_LIMIT", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_info, threadpool_limits

_IN_CPU = ContextVar("wide_cpu", default=False)
COLUMNS = ("x0", "y0", "x1", "y1", "confidence")


@contextmanager
def single_cpu():
    """No accelerator or parallel matching. Restore caller's OpenCV settings."""
    if _IN_CPU.get():
        yield
        return
    old_threads = cv.getNumThreads()
    old_ocl = cv.ocl.useOpenCL()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    try:
        with threadpool_limits(1):
            threadpool_info()
            with threadpool_limits(1):
                if (cv.getNumThreads() != 1 or cv.ocl.useOpenCL()
                        or any(t["num_threads"] != 1 for t in threadpool_info())):
                    raise RuntimeError("require one CPU thread")
                token = _IN_CPU.set(True)
                try:
                    yield
                finally:
                    _IN_CPU.reset(token)
    finally:
        cv.setNumThreads(old_threads)
        cv.ocl.setUseOpenCL(old_ocl)


def _features(image, mask):
    image, mask = np.asarray(image), np.asarray(mask)
    if (image.ndim != 2 or mask.shape != image.shape or min(image.shape) < 32
            or mask.dtype.kind != "b" or image.dtype.kind not in "iuf"):
        raise ValueError("need 2D numeric image and same-shape boolean validity mask")
    valid = mask & np.isfinite(image)
    if valid.sum() < 1024:
        return None
    lo, hi = np.percentile(image[valid], (1, 99))
    if not (hi > lo):
        return None
    pixels = np.zeros(image.shape, np.uint8)
    pixels[valid] = np.clip((image[valid].astype(float)-lo)*(255./(hi-lo)), 0, 255).astype(np.uint8)
    interior = cv.erode(valid.astype(np.uint8), np.ones((31, 31), np.uint8),
                        borderType=cv.BORDER_CONSTANT, borderValue=0)
    sift = cv.SIFT_create(4500, 3, .025, 12, 1.6)
    keys, features = sift.detectAndCompute(pixels, interior)
    if len(keys) < 2:
        return None
    # One orientation per occupied cell. Repeated patterns must compete with other cells.
    keep = {}
    for i in sorted(range(len(keys)), key=lambda j: -keys[j].response):
        x, y = keys[i].pt
        if interior[round(y), round(x)]:
            keep.setdefault((int(x//4), int(y//4)), i)
    if len(keep) < 2:
        return None
    idx = list(keep.values())
    descriptors = features[idx]
    root = np.sqrt(descriptors/np.maximum(1., descriptors.sum(axis=1, keepdims=True)))
    return pixels.astype(np.float32), [keys[i] for i in idx], root


def _mutual(f, g):
    matcher = cv.BFMatcher(cv.NORM_L2)

    def accepted(a, b):
        hits = {}
        for u, v in matcher.knnMatch(a, b, k=2):
            if u.distance < .76*v.distance and u.distance <= .55:
                hits[u.queryIdx] = (u.trainIdx, u.distance/v.distance)
        return hits
    fw, bw = accepted(f, g), accepted(g, f)
    for i, (j, ratio) in fw.items():
        if j in bw and bw[j][0] == i:
            yield i, j, max(ratio, bw[j][1])


def _refine(a, b, p, q):
    u = cv.getRectSubPix(a, (19, 19), p)
    v = cv.getRectSubPix(b, (27, 27), q)
    if u.std() < 1e-5:
        return None
    z = cv.matchTemplate(v, u, cv.TM_CCOEFF_NORMED)
    j, i = np.unravel_index(z.argmax(), z.shape)
    peak = float(z[j, i])
    if i in (0, 8) or j in (0, 8) or peak < .65:
        return None

    def step(l, r):
        den = float(l)+float(r)-2*peak
        return .5*(float(l)-float(r))/den if den < 0 else 0.
    return (q[0]+i-4+step(z[j, i-1], z[j, i+1]),
            q[1]+j-4+step(z[j-1, i], z[j+1, i]), min(1., peak))


def _trend(ties):
    """Consensus removes obviously unrelated rows. Never apply this as camera correction."""
    x = (ties[:, 0]+ties[:, 2])*.5
    y = ties[:, 3]-ties[:, 1]
    ids = np.argsort(-ties[:, 4], kind="stable")[:48]
    i, j = np.triu_indices(len(ids), 1)
    a, b = ids[i], ids[j]
    good = abs(x[a]-x[b]) >= 100
    a, b = a[good], b[good]
    slopes = (y[a]-y[b])/(x[a]-x[b])
    keep = abs(slopes) <= .25
    slopes = np.r_[0., slopes[keep]]
    intercepts = np.r_[np.median(y), y[a[keep]]-slopes[1:]*x[a[keep]]]
    count = [np.count_nonzero(abs(y-m*x-c) <= 6.) for m, c in zip(slopes, intercepts)]
    k = int(np.argmax(count))
    m, c = slopes[k], intercepts[k]
    c = np.median((y-m*x)[abs(y-m*x-c) <= 6.])
    return ties[abs(y-m*x-c) <= 6.], float(m), float(c)


def _neighbors(ties):
    keep = []
    tree = cKDTree(ties[:, :2])
    disp = ties[:, 2:4]-ties[:, :2]
    for i, t in enumerate(ties):
        candidates = tree.query_ball_point(t[:2], 240, workers=1)
        r = np.linalg.norm(ties[candidates, :2]-t[:2], axis=1)
        s = np.linalg.norm(ties[candidates, 2:4]-t[2:4], axis=1)
        error = np.linalg.norm(disp[candidates]-disp[i], axis=1)
        if np.count_nonzero((s <= 240) & (error <= 5+.40*r) & (r > 0)) >= 3:
            keep.append(i)
    return ties[keep]


def supported(ties):
    return len(ties) >= 16 and all(np.ptp(x) >= 350 and len(np.unique(x//160)) >= 3
                                   for x in (ties[:, 0], ties[:, 2]))


def match_strips(image0, image1, valid0, valid1):
    """Return dict with status, ties float64[N,5] in crop pixels and stage counts.

    Pixel centers start at (0,0). No implicit transpose, resampling of input images,
    or metadata. Confidence is a ranking heuristic, not a calibrated probability.
    """
    out = dict(status="no_features", ties=np.empty((0, 5)), mutual=0, refined=0,
               trend_inliers=0, supported=0)
    with single_cpu():
        f, g = _features(image0, valid0), _features(image1, valid1)
        out.update(n0=len(f[1]) if f else 0, n1=len(g[1]) if g else 0)
        if not f or not g:
            return out
        candidates = []
        for i, j, ratio in _mutual(f[2], g[2]):
            out["mutual"] += 1
            u, v = f[1][i], g[1][j]
            if not .65 <= v.size/u.size <= 1.54:
                continue
            hit = _refine(f[0], g[0], u.pt, v.pt)
            if hit:
                x, y, ncc = hit
                candidates.append((*u.pt, x, y, (1-ratio)*ncc))
        out["refined"] = len(candidates)
        if len(candidates) < 16:
            out["status"] = "few_mutual_or_refined"
            return out
        consensus, m, c = _trend(np.asarray(candidates))
        clean = _neighbors(consensus)
        out.update(trend_inliers=len(consensus), row_slope=m, row_intercept=c, supported=len(clean))
        if supported(clean):
            out.update(status="ok", ties=clean)
        else:
            out.update(status="insufficient_spatial_support")
    return out
