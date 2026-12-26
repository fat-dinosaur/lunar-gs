"""Exploratory camera necessity test, fixed E019 soft action. No actual offsets as inputs."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import T, U, C, support, geometry, ticks, np, require, Fraction as F
from shape_evidence.outer import _inverse
from certified_patch import scan
from shape_continuum import branches


def transformed(tight):
    ref = scan(*tight, shift_m=(0, 0), cap_m="33/8", linked=True)
    require(not ref.empty, "empty reparameterized scan")
    return tuple(map(ticks, ref.envelope_m()))


def bounds(edges, a, b):
    """Relax the unknown common horizontal shift, enumerate the differential shift."""
    left, right = edges
    for k in range(-16, 17):
        # d_R - d_L = k/128. Sum and difference of shifts obey a diamond constraint.
        pad = (16-abs(k))*(T//1024)
        delta = k*(T//128)
        lo = np.maximum(a, left-delta-pad)
        hi = np.minimum(b, right-delta+pad)
        if (lo <= hi).all():
            yield k, lo, hi


def check(edges, z, a, b, v):
    """Return exact ratios over the new outer relaxations, or fail on empty support."""
    caps, keys = {}, []
    disk = ((np.indices((27, 27))-13)**2).sum(axis=0) <= 4
    for k, lo, hi in bounds(edges, a, b):
        live = False
        for block in branches(z, lo, hi, "soft"):
            for center, h in zip(block.centers, block.upper, strict=True):
                key = block.sign, int(center)
                caps[key] = max(caps.get(key, 0), int(h[disk.ravel()].sum()))
                live = True
        if live:
            keys.append(k)
    ratios = [F(sign*int(v[geometry(c)[0]].sum()), den)
              for (sign, c), den in caps.items() if den]
    require(bool(ratios), "empty offset relaxation")
    return min(ratios), keys


def shift_pairs(edges, h):
    """Try all camera shifts. h is [candidates,33,33] in 1/64 m; test interior columns."""
    require(h.dtype == np.int32 and abs(h).max() <= 256, "height ticks")
    lo, hi = (p[:, 1:-1]//(T//16384) for p in edges)
    require(all((p % (T//16384) == 0).all() for p in edges), "scan units")
    middle = h[:, :, 1:-1]
    base = middle*256
    for s in range(-16, 17):
        # s=d_L+d_R, k=d_R-d_L in 1/128 m. Evaluate at x-s/256.
        other = h[:, :, :-2] if s >= 0 else h[:, :, 2:]
        interp = base+abs(s)*(other-middle)
        low = (lo-interp).max((1, 2))
        high = (hi-interp).min((1, 2))
        for i in range(-8, 9):
            if 1 <= abs(s-i) <= 8 and i:
                correction = (s-2*i)*128
                yield i, s-i, (low <= correction) & (correction <= high)


def overlap_gap(tight, h, i, j):
    """Integer overlap test for one template and offset pair. Positive excludes."""
    lo, hi = tight
    p = int(h[0, 1]-h[0, 0])
    height = np.concatenate([h[:, :1]+np.arange(-8, 0)*p, h, h[:, -1:]+np.arange(1, 9)*p], axis=1)
    require(abs(height).max() <= 256 and abs(np.diff(height, axis=1)).max() <= 16, "extension")

    def weights(sign, shift):
        # Shift the box grid by 1/2 to make all boundaries integral multiples of M.
        knot = np.arange(-8, 41)*2048+16*(sign*height+shift)+1024
        w = np.diff(knot, axis=1)//16
        left = (knot[:, :-1, None]+w[:, :, None]*np.arange(16)).reshape(33, -1)
        length = np.repeat(w, 16, axis=1)
        box = left//2048
        first = np.minimum(length, 2048-left % 2048)
        return left, left+length, ((box, first), (box+1, length-first))

    x0, x1, left = weights(-1, i)
    y0, y1, right = weights(1, j)
    common = np.zeros((33, 33, 33), np.int64)
    for a, wa in left:
        for b, wb in right:
            row, col = np.nonzero((a >= 0) & (b >= 0) & (a < 33) & (b < 33) & (wa > 0) & (wb > 0))
            amount = np.minimum(wa[row, col], wb[row, col])
            np.add.at(common, (row, a[row, col], b[row, col]), amount)
    require(common.max() <= 2048, "overlap exceeds a full box")
    demand = np.maximum(lo[0, :, :, None]-hi[1, :, None, :], lo[1, :, None, :]-hi[0, :, :, None])
    gap = demand-2*(2048-common)
    r, a, b = np.unravel_index(gap.argmax(), gap.shape)

    # Independent intersection check on the most violated pair of boxes.
    def cut(start, stop, index):
        w = np.maximum(0, np.minimum(stop[r], 2048*(index+1))-np.maximum(start[r], 2048*index))
        require(w.sum() == 2048, "incomplete selected box")
        return w

    amount = np.minimum(cut(x0, x1, a), cut(y0, y1, b)).sum()
    require(common[r, a, b] == amount, "overlap arithmetic")
    return int(gap[r, a, b])


def bad_templates(edges, tight, z, v, reg):
    """Screen all sub-quarter registered alternatives. Stop overlap checks on first survivor."""
    data, _, _, sums = support.templates()
    before, after, trials = 0, 0, 0
    survivor, margin = False, None
    for (sign, k) in reg.support.branches:
        x, y = C[k]
        num = sign*int(v[geometry(k)[0]].sum())
        active = reg.support.mask[int(sign == 1), k]
        bad = np.flatnonzero(active & (4*num < sums*U))
        before += len(bad)
        for start in range(0, len(bad), 128):
            choice = bad[start:start+128]
            rel = data[18-y:51-y, 18-x:51-x, choice].transpose(2, 0, 1).astype(np.int32)
            h = (z//U).astype(np.int32)+sign*rel
            mask = np.zeros(len(h), bool)
            for i, j, keep in shift_pairs(edges, h):
                mask |= keep
                if survivor:
                    continue
                for idx in np.flatnonzero(keep):
                    violation = overlap_gap(tight, h[idx], i, j)
                    trials += 1
                    if violation <= 0:
                        survivor = True
                        break
                    margin = violation if margin is None else min(violation, margin)
            after += int(mask.sum())
    return dict(bad_templates=before, bad_after_shift=after, overlap_tested=trials,
                overlap_exhausted=not survivor, least_margin=None if survivor else margin)


def verify(scene, z, a, b, v, reg):
    _, tight = _inverse()(scene["codes"])
    edges = transformed(tight)
    ratio, keys = check(edges, z, a, b, v)
    bad = bad_templates(edges, tight, z, v, reg)
    # Audit only, after completing the camera test.
    d0, d1 = scene["metadata"]["shifts_128"]
    true_k = d1-d0
    require(true_k in keys, "true offset removed")
    lo, hi = {k: (l, r) for k, l, r in bounds(edges, a, b)}[true_k]
    t = ticks(scene["truth_m"])
    require((lo <= t) & (t <= hi), "truth removed")
    h = (t//U).astype(np.int32)
    kept = [(i, j) for i, j, valid in shift_pairs(edges, h[None]) if valid[0]]
    require((d0, d1) in kept, "interpolation lost truth")
    require(overlap_gap(tight, h, d0, d1) <= 0, "overlap excluded truth")
    return ratio, keys, bad
