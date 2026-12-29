"""R287. Bidirectional gradient orientation correlation on equal-area cells."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(287)
SIDE, LIMIT = 64, 20
GRID = (416, 32, 23, 18)
OFF = np.arange(-LIMIT, LIMIT+1)
YY, XX = np.meshgrid(OFF, OFF, indexing="ij")
R = np.array([(x*x, x*y, y*y, x, y, 1.) for y in (-1, 0, 1) for x in (-1, 0, 1)])
INV = np.linalg.pinv(R)


def length(v):
    return float(np.hypot(*v))


def orient(image, sigma):
    """Two channels encode the unoriented normal (double angle)."""
    root = np.sqrt(image.astype(np.float32)) * np.float32(255/np.sqrt(4095))
    rad = int(3*sigma)
    z = cv.GaussianBlur(root, (2*rad+1,)*2, sigma)
    x = cv.Sobel(z, cv.CV_32F, 1, 0, ksize=3, scale=0.125)
    y = cv.Sobel(z, cv.CV_32F, 0, 1, ksize=3, scale=0.125)
    w = 1/(x*x+y*y+1)
    return cv.merge(((x*x-y*y)*w, (2*x*y)*w))


def surface(a, b, x, y):
    w = a[y:y+SIDE, x:x+SIDE]
    if cv.meanStdDev(w)[1].max() < 1e-6:
        return np.zeros(XX.shape, np.float32)
    region = b[y-LIMIT:y+LIMIT+SIDE, x-LIMIT:x+LIMIT+SIDE]
    return cv.matchTemplate(region, w, cv.TM_CCOEFF_NORMED)


def peak(f):
    """Track integer peak, competitor, and subpixel optimum separately."""
    row, col = divmod(int(f.argmax()), f.shape[1])
    p = float(f[row, col])
    u, v = col-LIMIT, row-LIMIT
    sep = p-float(f[(XX-u)**2+(YY-v)**2 > 16].max())
    d = np.array([u, v], dtype=float)
    if max(abs(u), abs(v)) == LIMIT:
        return p, sep, d, False
    a, b, c, g, h, _ = INV @ f[row-1:row+2, col-1:col+2].ravel()
    det = 4*a*c-b*b
    if a >= 0 or det <= 0:
        return p, sep, d, False
    delta = np.array([b*h-2*c*g, b*g-2*a*h])/det
    if np.max(np.abs(delta)) > 1:
        return p, sep, d, False
    return p, sep, d+delta, True


def symmetric(p, q):
    return (p[2]-q[2])/2, length(p[2]+q[2])


def positions(grid):
    x0, y0, nx, ny = grid
    for i in range(ny):
        for j in range(nx):
            x, y = x0+SIDE*j, y0+SIDE*i
            tile = (int(3*(i+.5)/ny)*4 + int(4*(j+.5)/nx))
            yield x, y, tile


def evaluate(a, b, grid=GRID, valid=None):
    x0, y0, nx, ny = grid
    m = LIMIT+7
    if (a.shape != b.shape or a.ndim != 2 or x0 < m or y0 < m or
            a.shape[1] < x0+nx*SIDE+m or a.shape[0] < y0+ny*SIDE+m):
        raise ValueError("rectified support")
    rows = []
    for x, y, tile in positions(grid):
        win = np.s_[y-m:y+SIDE+m, x-m:x+SIDE+m]
        good = valid is None or valid[win].all()
        crop = np.s_[y:y+SIDE, x:x+SIDE]
        dark = max(np.mean(z[crop] <= 16) for z in (a, b))
        clip = max(np.mean(z[crop] >= 4080) for z in (a, b))
        photo = "clip" if clip >= .05 else ("dark" if dark >= .25 else "rest")
        rows.append(dict(x=x, y=y, tile=tile, photo=photo, valid=bool(good), pairs=[]))

    pooled = []
    for sigma in (1., 2.):
        aa, bb = orient(a, sigma), orient(b, sigma)
        avg = np.zeros((2, *XX.shape), float)
        n = 0
        for item in rows:
            if not item["valid"]:
                continue
            x, y = item["x"], item["y"]
            f, g = surface(aa, bb, x, y), surface(bb, aa, x, y)
            avg[0] += f
            avg[1] += g
            n += 1
            item["pairs"].append((peak(f), peak(g)))
        del aa, bb
        p, q = map(peak, avg/max(1, n))
        d, back = symmetric(p, q)
        pooled.append(dict(d=d.tolist() if p[3] and q[3] else None, back=back,
                           peak=min(p[0], q[0]), margin=min(p[1], q[1]),
                           zero=float(avg[:, LIMIT, LIMIT].mean()/max(1, n))))

    for t in rows:
        pairs = t.pop("pairs")
        t.update(ok=False)
        if not t["valid"]:
            continue
        (d1, back1), (d2, back2) = [symmetric(*pair) for pair in pairs]
        peaks = [p for pair in pairs for p in pair]
        score = min(p[0] for p in peaks)
        margin = min(p[1] for p in peaks)
        err = max(back1, back2)
        scales = length(d1-d2)
        valid_peak = all(p[3] for p in peaks)
        ok = valid_peak and score >= .20 and margin >= .05 and err <= .8 and scales <= .5
        t.update(ok=bool(ok), interior=bool(valid_peak), score=score, margin=margin,
                 back=err, scales=scales, d=((d1+d2)/2).tolist() if valid_peak else None)
    return pooled, rows


def distribution(values):
    if len(values) == 0:
        return None
    values = np.asarray(values)
    return np.quantile(values, [.50, .90, .95]).tolist()


def summary(pooled, rows):
    support = [r for r in rows if r["ok"]]
    out = dict(cells=len(rows), complete=sum(t["valid"] for t in rows), count=len(support),
               tiles=len(set(t["tile"] for t in support)), pooled=pooled, d=None)
    if not support:
        return out
    d = np.asarray([r["d"] for r in support])
    mid = np.median(d, axis=0)
    amp = np.linalg.norm(d, axis=1)
    out.update(d=mid.tolist(), amplitude=distribution(amp), tail_gt1=int((amp > 1).sum()),
               residual=distribution(np.linalg.norm(d-mid, axis=1)),
               tiles_d={str(k): np.median([r["d"] for r in support if r["tile"] == k], axis=0).tolist()
                        for k in sorted(set(t["tile"] for t in support))})
    return out


def station(eyes):
    """This label describes image motion only. No noise-to-truth calibration is implied."""
    if any(e["count"] < .10*e["cells"] or e["tiles"] < 8 or e["d"] is None for e in eyes):
        return dict(signal="thin")
    values = [d for e in eyes for d in (e["d"], *(p["d"] for p in e["pooled"]))]
    if any(d is None for d in values):
        return dict(signal="no_peak")
    vectors = np.asarray(values)
    med = np.median(vectors, axis=0)
    radius = float(np.max(np.linalg.norm(vectors-med, axis=1)))
    labels = np.linalg.norm(vectors, axis=1) > 1
    result = "disagree"
    if radius <= .75:
        if labels.all():
            result = "large"
        elif not labels.any():
            result = "small"
    return dict(signal=result, d=med.tolist(), radius=radius)
