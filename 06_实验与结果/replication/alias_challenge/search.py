"""Image-only affine search. Identical proposal pool for the paired comparison."""
from time import perf_counter

import numpy as np

from kernels import core


METHODS = ("Ijoint", "Bjoint", "I", "B", "I4")
BOUND = 1024.


def axes(dense):
    return (np.arange(-BOUND, BOUND+0.1, 8. if dense else 16.),
            np.arange(-36., 36.1, 1.5 if dense else 3.))


def score(method, cameras, layers, hh, bb, pitch, half):
    if method == "B":
        scores = core.evidence(cameras, layers, hh, bb, pitch, half, chunks=80)
        return core.reduce(scores, "balanced")
    return core.cube(cameras, layers, hh, bb, pitch=pitch, half=half, chunks=80)


def coarse(method, cameras, layers):
    height, bias = axes(method == "I4")
    cube = score(method, cameras, layers, height, bias, 8., 11)
    if not np.isfinite(cube).all():
        raise ArithmeticError("missing support")
    seeds = [(p.height_m, p.bias_px) for p in core.peaks(cube, height, bias)]
    return seeds, int(cube.size)


def fine(method, cameras, layers, seed):
    height = seed[0] + np.arange(-40., 40.1, 2.)
    height = height[np.abs(height) <= BOUND]
    bias = seed[1] + np.arange(-4., 4.01, 0.5)
    cube = score(method, cameras, layers, height, bias, 4., 12)
    if not np.isfinite(cube).all():
        raise ArithmeticError("missing refinement support")
    i, j = np.unravel_index(np.argmax(cube), cube.shape)
    point = (float(height[i]+core.quad(cube[:, j], i, 2.)),
             float(bias[j]+core.quad(cube[i, :], j, 0.5)), float(cube[i, j]))
    return point, int(cube.size)


def ranked(fine_points, joint):
    kept = []
    for p in sorted(fine_points, key=lambda v: -v[2]):
        if joint and any(abs(p[0]-q[0]) < 120. and abs(p[1]-q[1]) < 12. for q in kept):
            continue
        kept.append(p)
        if len(kept) == 5:
            break
    return kept


def search(cameras, images, rotation=0):
    start = perf_counter()
    strips = tuple(core.Strip(data, 0) for data in images)
    wide = tuple(st.filtered(1.8, 6.) for st in strips)
    narrow = tuple(st.filtered(0.85, 4.) for st in strips)
    prep = perf_counter()-start
    proposal, elapsed, counts = {}, {}, {}
    order = ["I", "B", "I4"]
    k = rotation % 3
    order = order[k:]+order[:k]
    for m in order:
        start = perf_counter()
        proposal[m], counts[m] = coarse(m, cameras, wide)
        elapsed[m] = perf_counter()-start
    shared = sorted(set(proposal["I"]+proposal["B"]))
    result = {}
    for m in order:
        pool = proposal[m] if m == "I4" else shared
        cache = {}
        for seed in pool:
            start = perf_counter()
            p, size = fine(m, cameras, narrow, seed)
            cache[seed] = (p, size, perf_counter()-start)
        for joint in ([False, True] if m != "I4" else [False]):
            chosen = pool if joint else proposal[m]
            start = perf_counter()
            peaks = ranked([cache[seed][0] for seed in chosen], joint)
            ranking_time = perf_counter()-start
            cost = elapsed["I"]+elapsed["B"] if joint else elapsed[m]
            output = dict(peaks=peaks, coarse_n=counts[m],
                          fine_n=sum(cache[seed][1] for seed in chosen),
                          seconds=prep+cost+sum(cache[seed][2] for seed in chosen)+ranking_time)
            result[m+"joint" if joint else m] = output
    if result["Ijoint"]["fine_n"] != result["Bjoint"]["fine_n"]:
        raise RuntimeError("unequal candidate pools")
    return dict(methods=result, coarse=proposal, prep=prep, coarse_seconds=elapsed)


def gate(peaks, threshold=0.075):
    if not peaks:
        return "empty"
    height, bias, value = peaks[0]
    gap = value-(peaks[1][2] if len(peaks) > 1 else -1.)
    if BOUND-abs(height) < 64.:
        return "height_limit"
    if abs(bias) >= 35.:
        return "line_limit"
    if value < 0.38:
        return "weak"
    if gap < threshold:
        return "ambiguous"
    return "ok"
