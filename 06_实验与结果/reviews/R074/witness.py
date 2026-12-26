"""Evaluate public integer witnesses and exact exclusions without a search solver."""
from model import np, must, F, X, Y, C, D, DISK, RING, RAD, TOLL, CROP, close
from paired_relief import _components
from paired_relief.sensor import observe
from shape_evidence.support import templates


def replace(a, parts):
    dest = a.copy(order="C")
    start = 0
    for pos, n, value in parts:
        must(all(type(t) is int for t in (pos, n, value)) and
             start <= pos < pos+n <= dest.size, "invalid run")
        dest.flat[pos:pos+n] = value
        start = pos+n
    return dest


def projection(t, mat, eps, shifts):
    """Direct material-cell intersection with each unit box. No cumulative primitive."""
    must((abs(t) <= 256).all() and (abs(np.diff(t, axis=1)) <= 16).all(), "sensor geometry")
    must((mat >= 0) & (mat <= 4096), "material")
    must(abs(eps) <= 4, "noise")
    edges = (np.arange(-1, 35)*2048-1024)[:, None]
    x = np.arange(-8, 41)
    out = []
    for sign, shift in zip((-1, 1), shifts, strict=True):
        must(1 <= abs(shift) <= 8, "sensor offset")
        nodes = 2048*x+16*(sign*t+shift)
        left = nodes[:, :-1, None]+np.diff(nodes, axis=1)[:, :, None]*np.arange(16)//16
        knots = np.column_stack([left.reshape(33, 768), nodes[:, -1]])
        w = np.minimum(edges[1:], knots[:, None, 1:])-np.maximum(edges[:-1], knots[:, None, :-1])
        np.maximum(w, 0, out=w)
        must(w.sum(axis=-1) == 2048, "box width")
        out.append((w*mat[:, None]).sum(axis=-1))
    boxes = np.stack(out)
    blurred = boxes[:, :, :-2]+6*boxes[:, :, 1:-1]+boxes[:, :, 2:]
    clean, remainder = np.divmod(blurred+eps*2048, 16384)
    return np.clip(clean+(remainder >= 8192), 0, 4096), boxes


def shape(h, k):
    f = h.reshape(33, 33)
    must(h.min() >= 0 and not h[D[k] >= 13].any(), "support")
    for g, mid in zip((f, f.T), C[k]):
        for outward in (g[:, mid:], g[:, mid::-1]):
            step = np.diff(outward, axis=1)
            must((step <= 16) & (step >= -56), "outward step")
    # Compare max and min within each orbit, identified by its unordered radii.
    a, b = np.indices((27, 27)).reshape(2, -1)-13
    key = np.maximum(abs(a), abs(b))*14+np.minimum(abs(a), abs(b))
    low, high = np.full(196, 99999), np.zeros(196, int)
    np.minimum.at(low, key, h[CROP[k]])
    np.maximum.at(high, key, h[CROP[k]])
    must(high[key]-low[key] <= TOLL, "D4")


def registered(h):
    """Only the bounding square can be the template's true center."""
    on = h > 0
    midpoint = (int(X[on].min()+X[on].max()), int(Y[on].min()+Y[on].max()))
    if any(v % 2 for v in midpoint):
        return False
    xy = tuple(v//2 for v in midpoint)
    if xy not in C:
        return False
    k = C.index(xy)
    if (h[D[k] >= 13] != 0).any():
        return False
    data = templates()[0][5:32, 5:32].reshape(729, -1)
    mask = np.ones(data.shape[1], bool)
    for i, value in enumerate(h[CROP[k]]):
        mask &= value == data[i].astype(np.int32)*4
        if not mask.any():
            return False
    return True


def alternative(seed, scene, group, edits, sign, k):
    plane, relief, mats, offsets, eps, _ = _components(seed, group)
    old = plane+sign*relief
    t = plane.copy()
    t[:, 8:41] = replace(old[:, 8:41], edits["h64"])
    mat = replace(mats[1], edits["light"])
    noise = replace(eps, edits["noise"])
    for field, material, e in ((old, mats[1], eps), (t, mat, noise)):
        codes, boxes = projection(field, material, e, offsets)
        ref, raw = observe(field, material, offsets, e)
        must((codes == ref) & (codes == scene["codes"]), "same-code failure")
        must(boxes == raw, "different integral")
    h = (t-plane)[:, 8:41].ravel()*4
    shape(sign*h, k)
    must(registered(relief[:, 8:41].ravel()*4), "true template expected")
    valid = (((32 <= mat) & (mat <= 160)) | ((3936 <= mat) & (mat <= 4064))) & (mat % 4 == 0)
    return h, dict(changed_cells=int((t != old).sum()), changed_material=int((mat != mats[1]).sum()),
                   changed_noise=int((noise != eps).sum()), template=registered(sign*h),
                   outside_B_tones=int((~valid).sum()), disk_sum64=int(sign*h[DISK[k]].sum()//4))


def live(prediction, sign, k, residual, shifts):
    _, domains, _, _, (gaps, l, h, _) = prediction
    f = sign*residual
    shape(f, k)
    for b in (domains[0], domains[2], domains[4]):
        i = b.index(sign, k)
        must((b.a[i] <= f) & (f <= b.c[i]), "lost world")
    must(not any(p < residual[j] < q for j, p, q in gaps), "gap violated")
    delta = 2*(shifts[1]-shifts[0])
    must((l <= residual+delta) & (residual+delta <= h), "zero-shift rescan")
    left, right = domains[-1].delta[i]
    must(left <= -sign*delta <= right, "lost offset")
    must(len(DISK[k]) == 13 and len(RING[k]) == 216 and f[DISK[k]].sum() > 0, "bad disk")


def separation(prediction, contact):
    """Verify a separating contact at every old tie not already separated by the new bound."""
    z, domains, actions, rho, (_, _, _, (low, high)) = prediction
    if rho[3] > rho[0]:
        return
    b = domains[0]
    tied = {i for i, v in b.ratios(actions[0]).items() if v == rho[0]}
    for w in contact:
        s, cx, cy = w["branch"]
        k = C.index((cx, cy))
        i = b.index(s, k)
        tied.remove(i)
        x, y, side = (w[n] for n in ("x", "y", "side"))
        at = 33*y+x
        must(side in (-1, 1) and z[at]+s*b.c[i, at] == w["t"], "contact height")
        # Recompute with exact rationals in metres. All unknown shifts in [-1/16,1/16].
        p = F(x)+F(side*w["t"], 512)
        q = 2*x-p

        def span(view, code):
            start, n = code
            must(0 <= start < start+n <= 33, "span")
            cuts = np.s_[view, y, start:start+n]
            return (F(start)-F(1, 2), F(start+n)-F(1, 2),
                    F(int(high[cuts].sum()), 4096), n-F(int(low[cuts].sum()), 4096))

        l, r, ls, ds = span(int(side > 0), w["src"])
        a, c, lt, dt = span(int(side < 0), w["dst"])
        e = min(F(9, 7)*ls+dt, F(9, 7)*ds+lt)
        must(min(F(7, 9)*(r-l), c-a) > e, "insufficient span")
        slacks = []
        for slope in (F(7, 9), F(9, 7)):
            toll = (1+slope)/16
            slacks.extend([(q+slope*(r-p)-a-toll-e)*512/(1+slope),
                           (c-q+slope*(p-l)-toll-e)*512/(1+slope)])
        must(min(slacks) > 0, "contact not separated")
        # Reachability from this single contact by direct axis and D4 sweeps.
        init = np.full((1, 1089), 100000, np.int32)
        init[0, at] = b.c[i, at]
        reachable = close(init, np.array([k]), False)[0]
        forced = sorted(j for j in DISK[k] if reachable[j] == b.c[i, j])
        must(forced and forced == sorted(w["forced_inner_indices"]) and
             min(slacks)*len(forced) == F(w["drop"]), "not a tight path")
    must(not tied, "unverified worst tie")
