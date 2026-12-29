"""R312 image-only rules. d0 is 30 degrees. No depth, score, camera or mask arguments."""
import cv2 as cv
import numpy as np

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
METHODS = ("E", "A", "W", "C", "BE", "BA", "BW", "B", "T")


def need(condition, label):
    if not condition:
        raise ValueError(label)


def connected(diff, high):
    """The mean of the central pair is used for even populations."""
    count, labels = cv.connectedComponents(high.astype(np.uint8), connectivity=8, ltype=cv.CV_32S)
    sign0 = np.zeros_like(high)
    mixed = np.zeros_like(high)
    if count == 1:
        return sign0, mixed, dict(components=0, mixed=0, ties=0, largest=0)
    lab, val = labels[high], diff[high]
    sizes = np.bincount(lab, minlength=count)[1:]
    values = val[np.lexsort((val, lab))]
    stop = np.cumsum(sizes)
    start = stop-sizes
    signed = values[start+(sizes-1)//2]+values[start+sizes//2]
    both = (values[start] < 0) & (values[stop-1] > 0)
    sign0[high] = (signed >= 0)[lab-1]
    mixed[high] = both[lab-1]
    return sign0, mixed, dict(components=count-1, mixed=int(both.sum()),
                             ties=int((signed == 0).sum()), largest=int(sizes.max()))


def belt(high, low, select0):
    """Signed nearest distance on the low-only side, 0 for tie or no vote."""
    fronts = [(high & select0).astype(np.uint8), (high & ~select0).astype(np.uint8)]
    eligible = low.copy()
    distance = np.zeros_like(low, dtype=np.int8)
    tied = np.zeros_like(low)
    kernel = np.ones((3, 3), np.uint8)
    for s in range(1, 5):
        a, b = [cv.dilate(f, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0).astype(bool)
                & eligible for f in fronts]
        distance[a & ~b], distance[b & ~a] = s, -s
        tied |= a & b
        eligible &= ~(a | b)
        fronts = [a.astype(np.uint8), b.astype(np.uint8)]
    return distance, tied


def layout(a, b):
    """Topology and 64 by 64 offsets use the full image before the bands are read."""
    need(a.shape == b.shape and a.ndim == 2, "input shape")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a-b
    high = valid & (np.abs(diff) > 4)
    low = valid & ~high
    selected, mixed, info = connected(diff, high)
    dist, tied = belt(high, low, selected)
    offsets = np.zeros_like(a)
    support = []
    for i in range(0, a.shape[0], 64):
        for j in range(0, a.shape[1], 64):
            box = np.s_[i:i+64, j:j+64]
            vals = diff[box][low[box]]
            if len(vals):
                center = float(np.median(vals))
                offsets[box] = center
                support.append(center)
    info.update(occupied_tiles=len(support), high=int(high.sum()), low=int(low.sum()),
                tile_abs_max=max(map(abs, support), default=0.0),
                mixed_pixels=int(mixed.sum()), belt_tie=int(tied.sum()),
                belt_steps=[int((np.abs(dist) == j).sum()) for j in range(1, 5)])
    return dict(selected=selected, mixed=mixed, dist=dist, tied=tied, delta=offsets), info


def energy(photo, valid, disparity, yy):
    """Raw S windows. Only requested rows are evaluated, without an artificial band boundary."""
    h, w = disparity.shape
    need(photo.shape == valid.shape == (2, h, w), "photo shape")
    d = disparity[yy]
    en = np.zeros_like(d, dtype=np.float64)
    ok = np.zeros_like(d, dtype=bool)
    y, x = np.nonzero(np.isfinite(d))
    u = x-d[y, x]
    keep = ((yy[y] >= 4) & (yy[y]+4 < h) & (x >= 4) & (x+4 < w)
            & (u >= 4) & (np.floor(u)+5 < w))
    y, x, u = y[keep], x[keep], u[keep]
    offset = np.arange(-4, 5)
    for start in range(0, len(u), 4096):
        sl = slice(start, start+4096)
        i, j, v = y[sl], x[sl], u[sl]
        p = np.floor(v).astype(int)
        t = (v-p)[:, None, None]
        rows = yy[i, None, None]+offset[None, :, None]
        left = j[:, None, None]+offset
        right = p[:, None, None]+offset
        good = (valid[0, rows, left] & valid[1, rows, right]
                & valid[1, rows, right+1]).all((1, 2))
        l = photo[0, rows, left].astype(np.float64)
        r = (1-t)*photo[1, rows, right]+t*photo[1, rows, right+1]

        def power(image):
            z = image-image.mean((1, 2))[:, None, None]
            z[np.ptp(image, axis=(1, 2)) == 0] = 0.
            return (z*z).mean((1, 2))

        value = np.minimum(power(l), power(r))
        en[i[good], j[good]] = value[good]
        ok[i, j] = good
    return en, ok


def combine(a, b, e0, e1, meta):
    """Inputs all have the same shape. Absent measurements are NaN."""
    ok0, ok1 = np.isfinite(a), np.isfinite(b)
    both, union = ok0 & ok1, ok0 | ok1
    single = union & ~both
    high = both & (np.abs(a-b) > 4)
    low = both & ~high
    sel, dist, delta = meta["selected"], meta["dist"], meta["delta"]
    need(np.all((dist == 0) | low) and np.all(np.abs(dist) <= 4), "belt support")
    need(np.all((e0 >= 0) & (e1 >= 0)) and np.all(np.abs(delta) <= 4), "energy or median")
    fallback = np.where(ok0, a, b)
    weight = np.divide(e0, e0+e1, out=np.full_like(a, .5), where=e0+e1 > 0)
    energy_pick = np.where(e0 >= e1, a, b)
    block = np.where(sel, a, b)
    # Write weighted averages as a base plus a difference, preserving equality exactly.
    mean = (a+b)*.5
    weighted = b+weight*(a-b)
    corrected = b+delta*.5+weight*(a-b-delta)
    pick = np.where(dist > 0, a, b)
    smooth = np.where(dist != 0, corrected+(5-np.abs(dist))/5.*(pick-corrected), corrected)
    result = {}
    for name, small in zip(METHODS, (energy_pick, mean, weighted, corrected, energy_pick,
                                     mean, weighted, corrected, smooth), strict=True):
        large = block if name.startswith("B") or name == "T" else energy_pick
        x = np.where(both, np.where(high, large, small), fallback)
        need(np.array_equal(np.isfinite(x), union) and np.all(x[union] > 0), "output support")
        need(np.array_equal(x[single], fallback[single]), "singleton")
        need(np.all((x[high] == a[high]) | (x[high] == b[high])), "synthetic high")
        result[name] = x
    need(np.array_equal(result["T"][dist == 0], result["B"][dist == 0], equal_nan=True),
         "smoothing escaped")
    return result
