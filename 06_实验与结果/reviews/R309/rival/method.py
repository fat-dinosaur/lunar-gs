"""R309. Fixed five-way readout from a frozen disparity map and three images."""
import numpy as np

_CROP = np.s_[4:52, 18:86]


def _labels(witness):
    c = witness[_CROP]
    a = np.pad(c, 1, mode="edge")
    return np.stack((c, a[:-2, 1:-1], a[2:, 1:-1], a[1:-1, :-2], a[1:-1, 2:]), -1)


def _match(center, side, labels, sign):
    """Symmetric adaptive weighting of aligned 5x5 samples."""
    y = np.arange(4, 52)[:, None, None]
    x = np.arange(18, 86)[None, :, None]
    u = x + sign * labels
    j = np.floor(u).astype(np.intp)
    f = u - j

    def read(dy, dx):
        return ((1 - f) * side[y + dy, j + dx]
                + f * side[y + dy, j + dx + 1])

    ref, other = center[y, x], read(0, 0)
    num = np.zeros((2,) + labels.shape)
    den = np.zeros_like(num)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            a = center[y + dy, x + dx]
            b = read(dy, dx)
            price = np.minimum(np.abs(a - b), .16)
            spatial = (3 - abs(dx)) * (3 - abs(dy))
            for i, delta in enumerate((a - ref, b - other)):
                weight = spatial / (1 + (delta / .055)**2)
                num[i] += weight * price
                den[i] += weight
    return (num / den).mean(axis=0)


def _rivals(labels, cost, sign):
    """Sparse pair reductions. Positive signed column separation fixes depth order."""
    d = labels[:, ::sign]
    votes = (np.abs(d[..., :, None] - d[..., None, :]) <= .5).mean(-1)
    bid = cost[:, ::sign] + .008 * (1 - votes)
    front = np.full_like(d, np.inf)
    back = np.full_like(d, np.inf)
    for k in range(1, 13):
        # In signed order the left pixel must be closer to share a side ray.
        gap = d[:, :-k, :, None] - d[:, k:, None, :]
        err = np.abs(gap - k)
        extra = np.where((gap >= 1) & (err <= .5), .016 * err, np.inf)
        offer = (bid[:, :-k, :, None] + extra).min(axis=-2)
        np.minimum(front[:, k:], offer, out=front[:, k:])
        offer = (bid[:, k:, None, :] + extra).min(axis=-1)
        np.minimum(back[:, :-k], offer, out=back[:, :-k])
    return front[:, ::sign], back[:, ::sign]


def _prices(center, side, labels, sign):
    c = _match(center, side, labels, sign)
    front, back = _rivals(labels, c, sign)
    base = np.minimum(c, np.minimum(front, back))
    visible = np.minimum(.08, c - base)
    closer = np.minimum(.04, front - base)
    return c + .5 * visible, .018 + closer + np.clip(.018 + closer - visible, 0, .018)


def _paths(labels, cost, guide):
    """Aggregate eight independent paths. Each site has its own label set."""
    total = np.zeros_like(cost)
    for axis, diagonal in ((0, 0), (1, 0), (0, 1), (0, -1)):
        for direction in (1, -1):
            step = diagonal * direction if diagonal else 1
            d, c, g, out = (a.swapaxes(axis, 0)[::direction, ::step]
                            for a in (labels, cost, guide, total))
            lo = abs(diagonal)
            p, q = slice(0, d.shape[1] - lo), slice(lo, None)
            last = c[0]
            out[0] += last
            for t in range(1, d.shape[0]):
                delta = g[t, q] - g[t-1, p]
                cap = .012 + .043 / (1 + (delta / .05)**2)
                dist = d[t, q, :, None] - d[t-1, p, None, :]
                link = np.minimum(.008 * (dist / .5)**2, cap[:, None, None])
                prev = last[p]
                prev = prev - prev.min(axis=-1, keepdims=True)
                last = c[t].copy()
                last[q] += (link + prev[:, None, :]).min(axis=-1)
                out[t] += last
    return total


def choose(images, witness):
    """Return one of the original center/up/down/left/right labels per crop site."""
    data = np.asarray(images, dtype=np.float64)
    w = np.asarray(witness, dtype=np.float64)
    if data.shape != (3, 56, 104) or not np.all((0 <= data) & (data <= 1)):
        raise ValueError("expected three rectified grayscale images in [0, 1]")
    if (w.shape != (56, 104) or not np.all((2 <= w) & (w <= 14))
            or not np.array_equal(2*w, np.rint(2*w))):
        raise ValueError("expected frozen half-pixel disparity labels in [2, 14]")
    d = _labels(w)
    left, hidden_l = _prices(data[0], data[1], d, 1)
    right, hidden_r = _prices(data[0], data[2], d, -1)
    c = .5 * np.minimum(left + right, np.minimum(left + hidden_r, hidden_l + right))
    best = _paths(d, c, data[0][_CROP]).argmin(-1)
    out = w.copy()
    out[_CROP] = np.take_along_axis(d, best[..., None], -1)[..., 0]
    return out
