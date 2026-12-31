"""R384 one-proposal diagnostics. These checks use NO reference, and imply no accuracy."""
import numpy as np

from .rig78 import (AX, H, W, VW, X0, TOP, Y0, NX, NY, MIN_D, MAX_D, DELTA, LENS,
                    NEAR, FAR, require)

OFFSETS = np.arange(-4, 5)
PROBES = ("native", "minus2", "plus2", "up", "down", "via")
SENTINEL = (MIN_D-1)*16


def decode(raw):
    """Status 0 eligible, 1 solver invalid, 2 outside search, 3 nonpositive D."""
    require(raw.dtype == np.int16, "expected unmodified signed SGBM code")
    d = raw.astype(np.float64)/16.
    status = np.select([raw == SENTINEL, (d < MIN_D) | (d > MAX_D), d+DELTA <= 0.],
                       [1, 2, 3], default=0).astype("u1")
    return np.where(status == 0, d, np.nan), status


def collisions(u, y, d, width=W):
    """Diagnostic only. Compare continuous left samples falling into one rounded right bin."""
    xr = np.floor((u-d)+.5).astype(np.int64)
    require(np.all((xr >= 0) & (xr < width)), "invalid collision bin")
    _, inv, counts = np.unique(y.astype(np.int64)*width+xr, return_inverse=True, return_counts=True)
    near = np.full(counts.size, -np.inf)
    np.maximum.at(near, inv, d)
    return counts[inv] > 1, d < near[inv], int((counts > 1).sum())


def sample(image, mask, x, y):
    """Horizontal at integer rows, including just the nonzero weights at exact integers."""
    h, w = image.shape
    ok = (x >= 0) & (x <= w-1) & (y >= 0) & (y < h)
    safe = np.where(ok, x, 0.)
    row = np.where(ok, y, 0)
    i = np.floor(safe).astype(np.intp)
    j = np.ceil(safe).astype(np.intp)
    a = safe-i
    if mask is not None:
        ok &= mask[row, i] & mask[row, j]
    z = image[row, i]*(1.-a)+image[row, j]*a
    return z, ok & np.isfinite(z)


def corr(left, right, rows, ok):
    """Counts on native 0..255 scale. The lower/upper folds use global even/odd rows."""
    count = rows.sum(axis=(1, 2), keepdims=True)
    require(np.all(count > 0), "empty fold")
    a = np.where(rows, left, 0.)
    b = np.where(rows, right, 0.)
    a = (a-a.sum((1, 2), keepdims=True)/count)*rows
    b = (b-b.sum((1, 2), keepdims=True)/count)*rows
    power = lambda x: np.sum(x*x, axis=(1, 2))
    l2, r2 = power(a), power(b)
    enough = ok & (np.minimum(l2, r2) >= 4*count[:, 0, 0])
    return np.divide((a*b).sum((1, 2)), np.sqrt(l2*r2),
                     out=np.full(len(a), np.nan), where=enough)


def classify(scores):
    """A three-window horizontal test on each disjoint row set, no update of d."""
    good = np.isfinite(scores[:, :3]).all(axis=1)
    near = scores[:, 0]
    passed = good & (near >= .65) & (near-np.max(scores[:, 1:3], axis=1) >= .08)
    vertical = np.isfinite(scores[:, [0, 3, 4]]).all((1, 2))
    mean = scores.mean(axis=2)
    stress = vertical & (np.max(mean[:, 3:5], axis=1)-mean[:, 0] > .08)
    return good, passed, vertical, stress


def queries(gray, images, valid, u, v, d):
    """u,v in native axes. The two horizontal routes do not share a sampled right image."""
    x = u[:, None, None]+OFFSETS[None, None, :]
    y = v[:, None, None]+OFFSETS[None, :, None]
    band_y = y-Y0
    require(np.all((x >= 0) & (x < W)) and np.all((band_y >= 0) & (band_y < H)), "left taps")
    ref = gray[0, band_y, x].astype(float)
    even = np.broadcast_to((y % 2) == 0, ref.shape)
    scores = np.empty((len(u), len(PROBES), 2))
    support = np.empty((len(u), len(PROBES)), bool)
    disp = d[:, None, None]
    for i, (dd, dy) in enumerate(((0, 0), (-2, 0), (2, 0), (0, -1), (0, 1), (0, 0))):
        if i < 5:
            target, mask = sample(gray[1], None, x-(disp+dd), band_y+dy)
            if i == 0:
                direct = target
        else:
            # Independent coordinates in common-K axes. The intermediate pixels were
            # generated once by the rational warp, and here queried a second time.
            target, mask = sample(images[1], valid[1], (x-AX)-(disp+DELTA), band_y)
            target *= 255.
        ready = mask.all(axis=(1, 2))
        support[:, i] = ready
        scores[:, i, 0] = corr(ref, target, even, ready)
        scores[:, i, 1] = corr(ref, target, ~even, ready)
    delta = np.abs(target-direct).max(axis=(1, 2))
    return scores, support, delta


def assess(inputs, raw):
    """Preserve the core denominator, solver codes and flags. No inferred field."""
    require(raw.shape == (NY, NX), "wrong core")
    gray, images, valid = (inputs[k] for k in ("gray8", "images", "valid"))
    require(gray.shape == (2, H, W) and images.shape == valid.shape == (2, H, VW), "wrong band")
    d, status = decode(raw)
    rows, cols = np.nonzero(status == 0)
    u, v, dd = cols+X0, rows+TOP, d[rows, cols]
    D = dd+DELTA
    z = LENS.fb/D
    x_virtual = u-AX
    v_virtual = v-Y0

    def pack(values):
        result = np.zeros(raw.shape+values.shape[1:], dtype=values.dtype)
        result[rows, cols] = values
        return result

    solve = status == 0
    state = dict(code16=raw.copy(), status=status, sgbm=solve, D=np.asarray(d+DELTA, "<f8"))
    repeated, behind, groups = collisions(u, v, dd)
    old = (D >= 48) & (D <= 396)
    reparam = (D >= 192) & (D <= 1584)
    uv = np.stack((x_virtual, v_virtual), 1)
    frustum = LENS.guarded(uv) & LENS.guarded(uv-np.stack((D, np.zeros_like(D)), 1))
    flags = dict(original_nonpositive=dd <= 0, limit=(dd == MIN_D) | (dd == MAX_D),
                 near_limit=(dd <= MIN_D+1) | (dd >= MAX_D-1),
                 old_clip_ok=old, parameter4_ok=reparam,
                 nominal_z_ok=(z >= NEAR) & (z <= FAR), ray_guard_ok=frustum,
                 birth_default_ok=(D >= 48) & (D <= 80),
                 compact_center_ok=(cols-D >= 0) & (cols-D <= NX-1),
                 compact_window_ok=(cols-D >= 4) & (cols <= NX-5) & (rows >= 4) & (rows <= NY-5),
                 repeated=repeated, behind=behind)
    state.update({k: pack(a) for k, a in flags.items()})
    scores = np.empty((len(dd), len(PROBES), 2))
    support = np.empty((len(dd), len(PROBES)), bool)
    diff = np.empty(len(dd))
    for start in range(0, len(dd), 2048):
        sl = slice(start, start+2048)
        scores[sl], support[sl], diff[sl] = queries(gray, images, valid, u[sl], v[sl], dd[sl])
    good, passed, vert, stress = classify(scores)
    both = passed.all(1)
    ready = support[:, :3].all(1)
    usable = good.all(1)
    dark_or_flat = ready & ~usable
    comparable = support[:, 0] & support[:, -1]
    # Only detect a difference above floating rounding. Not a terrain metric.
    changed = comparable & (diff > 1e-4)
    state.update(tap_support=pack(support), usable_fold=pack(good), pass_fold=pack(passed),
                 both=pack(both), vertical_usable=pack(vert), vertical_flag=pack(stress),
                 via_diff=pack(changed))
    count = lambda a: int(np.count_nonzero(a))
    # Mutually exclusive all-centre ledger. Other flags intentionally overlap.
    ledger = dict(invalid_code=count(status == 1), outside_search=count(status == 2),
                  nonpositive_corrected=count(status == 3), no_horizontal_support=count(~ready),
                  low_contrast=count(dark_or_flat), not_both=count(usable & ~both),
                  both=count(both))
    require(sum(ledger.values()) == raw.size, "lost centers")
    stats = dict(centers=raw.size, answered=len(dd), ledger=ledger,
                 flags={name: count(vec) for name, vec in flags.items()},
                 groups=groups, even_pass=count(passed[:, 0]), odd_pass=count(passed[:, 1]),
                 vertical_usable=count(vert), vertical_flag=count(stress),
                 cross_query_supported=count(comparable), via_diff=count(changed),
                 both_in_old=count(both & old), both_in_parameter4=count(both & reparam),
                 both_behind=count(both & behind),
                 probe_counts={k: dict(requested=len(dd), taps=81*len(dd),
                                       supported=count(support[:, i]),
                                       two_folds_usable=count(np.isfinite(scores[:, i]).all(1)))
                               for i, k in enumerate(PROBES)})
    return state, stats
