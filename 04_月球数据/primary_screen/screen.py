"""A-only screening. No camera loading, image I/O, truth or scene labels."""
from dataclasses import dataclass
from functools import lru_cache
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from primary_reader import Block, PIDS, check_camera, interpolate

THRESHOLD = .96
CONTRAST = .003
HALF = .25
CHUNK = 256
GUARD = 1.e-9
PHASES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
ANCHORS = np.asarray([(x, y) for axis in PHASES for y in axis for x in axis], float)
ANCHORS.flags.writeable = False
PARTS = (slice(0, 49), slice(49, 85))


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=1)
def _windows():
    # Only the LF-pinned A1,A2 prefix. No geometry package or other epoch loaded.
    path = Path(__file__).resolve().parents[1]/"primary_gate/intervals.csv"
    with path.open("rb", buffering=0) as f:
        data = b"".join(f.readline() for _ in range(121)).replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() ==
            "dc8d54da53dcba10daa01fea6cf21a16a8f6c2f562bce395b6da33f7dace366f", "gate changed")
    rows = {(r["group"], int(r["k"])): (float(r["low_m"]), float(r["high_m"]))
            for r in csv.DictReader(data.decode("ascii").splitlines()) if r["half_m"] == "164"}
    return tuple((max(rows[p, k][0] for p in PIDS), min(rows[p, k][1] for p in PIDS))
                 for k in range(-7, 8))


def limits(k):
    require(type(k) is int and -7 <= k <= 7, "registered k required")
    return _windows()[k+7]


def grid(k):
    """Zero-aligned half metres, including both exact per-window endpoints."""
    low, high = limits(k)
    ticks = np.unique(np.r_[low, np.arange(np.ceil(2*low), np.floor(2*high)+1)/2, high])
    require(ticks[0] == low and ticks[-1] == high and
            np.all((np.diff(ticks) > 0.) & (np.diff(ticks) <= .5)), "incomplete grid")
    return ticks


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return tuple(zip(edges[::2].tolist(), (edges[1::2]-1).tolist()))


def maxima(score):
    """All finite local maxima as inclusive index runs, retaining equal plateaus and ends."""
    starts = np.r_[0, np.flatnonzero(score[1:] != score[:-1])+1]
    ends = np.r_[starts[1:]-1, len(score)-1]
    v = score[starts]
    outside = np.where(np.isfinite(v), v, -np.inf)
    keep = (np.isfinite(v) & (v > np.r_[-np.inf, outside[:-1]]) &
            (v > np.r_[outside[1:], -np.inf]))
    return tuple(zip(starts[keep].tolist(), ends[keep].tolist()))


def _sample(camera, block, e, n, h, shift):
    """Keep the reader's positive-contributor mask; require extra halo only for bounds."""
    hit = camera.project(e+shift[0], n+shift[1], h, min_margin=64.)
    u, v, ok = hit.sample, hit.line, hit.valid
    require(u.shape == v.shape == ok.shape == (len(h), len(e)) and ok.dtype == bool,
            "camera shape")
    ok = ok & np.isfinite(u+v) & (hit.margin >= 64.)
    val = interpolate(block, u, v, valid=ok)
    present = val.valid & np.isfinite(val.signal)
    require(np.all(np.abs(val.signal[present]) <= 1.001), "I/F outside reader range")
    flag = (~ok).any(axis=1).astype(np.uint8)
    flag |= (ok & ~present).any(axis=1).astype(np.uint8)*2
    x = np.where(present, u-block.window.sample0, 0.)
    y = np.where(present, v-block.window.line0, 0.)
    i, j = np.floor(x+.5).astype(int), np.floor(y+.5).astype(int)
    rows, cols = block.window.shape
    halo = present & (i > 0) & (i+1 < cols) & (j > 0) & (j+1 < rows)
    # Select a safe address for rejected entries, without making them valid.
    i, j = np.where(halo, i, 1), np.where(halo, j, 1)
    gx, gy = np.zeros_like(x), np.zeros_like(y)
    prev = None
    for dy in (-1, 0, 1):
        line = []
        for dx in (-1, 0, 1):
            q = block.signal[j+dy, i+dx]
            halo &= block.valid[j+dy, i+dx] & np.isfinite(q) & (abs(q) <= 1.001)
            if line:
                np.maximum(gx, abs(q-line[-1]), out=gx)
            if prev is not None:
                np.maximum(gy, abs(q-prev[dx+1]), out=gy)
            line.append(q)
        prev = line
    flag |= (present & ~halo).any(axis=1).astype(np.uint8)*4
    # .01 px at each end allows comparing two fast coordinates with a reference curve.
    du, dv = .84*HALF+.02, .027*HALF+.02
    radius = np.where(halo, du*gx+dv*gy+GUARD, np.inf)
    return val.signal, radius, flag


def _rms(x):
    return np.sqrt(np.mean(x*x, axis=1))


def _phase(a, b, ra, rb):
    """Central score and safe-direction diagnostic for the entire height cell."""
    a = a-a.mean(axis=1, keepdims=True)
    b = b-b.mean(axis=1, keepdims=True)
    da, db = _rms(a), _rms(b)
    ea, eb = _rms(ra), _rms(rb)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.clip(np.mean(a*b, axis=1)/(da*db), -1., 1.)
        # Direction of any nonzero vector inside a ball has a bounded unit chord.
        def chord(r, d):
            q = (r+GUARD)/np.maximum(d-GUARD, GUARD)
            t = np.minimum(q, 1.)
            return np.where((q < 1.) & (d > 2*GUARD),
                            t*np.sqrt(2./(1.+np.sqrt(1.-t*t))), 2.)
        distance = np.sqrt(np.maximum(0., 2.-2.*(corr+GUARD)))
        gap = np.maximum(0., distance-chord(ea, da)-chord(eb, db))
        upper = np.minimum(1., 1.-.5*gap*gap+GUARD)
    return corr, np.minimum(da, db), np.where(np.isfinite(upper), upper, 1.), np.minimum(da+ea, db+eb)


def _batch(k, cameras, blocks, h, shifts):
    a, b = [_sample(cameras[p], blocks[p], ANCHORS[:, 0], ANCHORS[:, 1]+256*k,
                    h[:, None], shifts[j]) for j, p in enumerate(PIDS)]
    phase = [_phase(a[0][:, s], b[0][:, s], a[1][:, s], b[1][:, s]) for s in PARTS]
    scores, contrast, upper, possible_contrast = [np.column_stack(t) for t in zip(*phase)]
    flags = np.column_stack((a[2], b[2]))
    missing = ((flags & 3) != 0).any(axis=1)
    scores[missing] = np.nan
    contrast[missing] = np.nan
    unknown = (flags != 0).any(axis=1)
    upper[unknown], possible_contrast[unknown] = 1., np.inf
    return scores, contrast, upper, possible_contrast, flags


@dataclass(frozen=True)
class Scan:
    k: int
    shifts: tuple
    h: np.ndarray                  # all sampled radial offsets, m
    score: np.ndarray              # min over phases; NaN for weak/absent evidence
    corr: np.ndarray               # [height, phase]
    contrast: np.ndarray           # lower of the two RMS contrasts in each phase
    upper: np.ndarray              # cell correlation upper diagnostics, by phase
    max_contrast: np.ndarray       # upper bound on the weaker contrast, by phase
    flags: np.ndarray              # [height, PID], geometry=1, value=2, halo=4
    possible: np.ndarray           # not excluded, including unknown
    peaks: tuple                   # inclusive index ranges, all finite maxima
    high: tuple                    # subset above threshold
    spans: tuple                   # connected outer components, m
    reasons: tuple

    @property
    def status(self):
        return "reject" if self.reasons else "conditional_cluster"


def _decision(h, corr, contrast, upper, max_contrast, flags):
    unknown = (flags != 0).any(axis=1)
    score = np.where(np.all(contrast >= CONTRAST, axis=1), corr.min(axis=1), np.nan)
    peaks = maxima(score)
    high = tuple((i, j) for i, j in peaks if score[i] >= THRESHOLD)
    possible = unknown | np.all((upper >= THRESHOLD) & (max_contrast >= CONTRAST), axis=1)
    require(not np.any((score >= THRESHOLD) & ~possible), "nominal candidate excluded")
    spans = tuple((float(h[i] if i == 0 else (h[i-1]+h[i])/2),
                   float(h[j] if j+1 == len(h) else (h[j]+h[j+1])/2))
                  for i, j in _runs(possible))
    reasons = []
    if unknown.any():
        reasons.append("unknown_support")
    if not np.isfinite(score).any():
        reasons.append("no_textured_pair")
    if not high:
        reasons.append("no_sample_witness")
    if len(high) > 1 or any(i < j for i, j in high):
        reasons.append("multiple_or_tied_peaks")
    if len(spans) > 1:
        reasons.append("separate_cells")
    if possible[0] or possible[-1]:
        reasons.append("domain_edge")
    if any(b-a > 4. for a, b in spans):
        reasons.append("broad")
    return score, possible, peaks, high, spans, tuple(reasons)


def screen(k, cameras, blocks, *, shifts=((0., 0.), (0., 0.))):
    """Scan one registered window, no truth, fitting seed, correction search or top-k."""
    h = grid(k)
    require(set(cameras) == set(blocks) == set(PIDS), "expected the A pair only")
    shifts = np.asarray(shifts, dtype=float)
    require(shifts.shape == (2, 2) and np.all(abs(shifts) <= 100.), "ground shifts in m")
    for p in PIDS:
        block = blocks[p]
        require(isinstance(block, Block) and block.pid == p and
                block.signal.shape == block.valid.shape == block.window.shape and
                block.valid.dtype == bool and min(block.window.shape) >= 3, "reader block")
        require(check_camera(cameras[p], p).startswith("batch"), "batch camera required")
    chunks = [_batch(k, cameras, blocks, h[t:t+CHUNK], shifts) for t in range(0, len(h), CHUNK)]
    data = [np.concatenate(v) for v in zip(*chunks)]
    score, possible, peaks, high, spans, reasons = _decision(h, *data)
    arrays = (h, score, *data, possible)
    for a in arrays:
        a.flags.writeable = False
    return Scan(k, tuple(map(tuple, shifts.tolist())), *arrays, peaks, high, spans, reasons)


def sweep(cameras, provide, *, shifts=((0., 0.), (0., 0.))):
    """Yield k=-7...+7 in order. provide(k) supplies approved in-memory Blocks only."""
    fixed = tuple(map(tuple, shifts))
    for k in range(-7, 8):
        yield screen(k, cameras, provide(k), shifts=fixed)
