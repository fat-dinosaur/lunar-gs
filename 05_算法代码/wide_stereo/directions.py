"""A controlled test of hypothesis density, context and directional evidence."""
from dataclasses import asdict
import numpy as np

from sweep import H_MIN, H_MAX, Peak, correlation, cropped, peaks, quad


def evidence(views, layers, heights, biases, pitch, half, chunks=80):
    """Return three co-located scores for radiance and E/S plane differences.

    All scores require the entire projected square. A missing or constant
    derivative is not counted as positive evidence for a unique match.
    """
    s, e = np.mgrid[-half:half+1, -half:half+1]*pitch
    ray = views[0].grid.radial(e, s)
    scores = np.full((3, len(heights), len(biases)), -np.inf, float)
    for start in range(0, len(heights), chunks):
        hh = heights[start:start+chunks, None, None]
        uv0, uv1 = (v.project(ray, hh) for v in views)
        left = layers[0].sample(uv0)
        de, ds = np.diff(left, axis=-1), np.diff(left, axis=-2)
        for j, b in enumerate(biases):
            right = layers[1].sample(uv1, b)
            scores[:, start:start+len(hh), j] = (
                correlation(left, right), correlation(de, np.diff(right, axis=-1)),
                correlation(ds, np.diff(right, axis=-2)))
    return scores


def reduce(scores, mode):
    if mode == "intensity":
        return scores[0]
    if mode == "balanced":
        return np.mean(scores, axis=0)
    raise ValueError(mode)


def refine(views, strips, guess, mode, fixed_bias=None):
    sub = cropped(views, strips, guess.height_m, guess.bias_px)
    layers = tuple(st.filtered(.85, 4.) for st in sub)
    heights = guess.height_m+np.arange(-40., 40.1, 2.)
    heights = heights[(heights >= H_MIN) & (heights <= H_MAX)]
    biases = guess.bias_px+np.arange(-4., 4.01, .5) if fixed_bias is None else np.array([fixed_bias])
    corr = reduce(evidence(views, layers, heights, biases, 4., 12), mode)
    i, j = np.unravel_index(np.argmax(corr), corr.shape)
    if not np.isfinite(corr[i, j]):
        return None
    return Peak(float(heights[i]+quad(corr[:, j], i, 2.)),
                float(biases[j]+quad(corr[i], j, .5)), float(corr[i, j]))


def ranking(views, strips, scores, hh, bb, mode, fixed_bias=None):
    c = reduce(scores, mode)
    ok = np.isfinite(c).any(axis=1)
    out = dict(n_heights=int(ok.sum()), n_evaluated=int(np.isfinite(c).sum()))
    if not ok.any():
        return dict(**out, status="no_overlap", coarse=[], refined=[])
    out.update(first_m=float(hh[ok][0]), last_m=float(hh[ok][-1]))
    candidates = peaks(c, hh, bb)
    out["coarse"] = list(map(asdict, candidates))
    fine = [refine(views, strips, q, mode, fixed_bias) for q in candidates]
    fine = sorted((p for p in fine if p is not None), key=lambda p: -p.score)
    out["refined"] = list(map(asdict, fine))
    if not fine:
        return dict(**out, status="no_refinement")
    top = fine[0]
    gap = top.score - (fine[1].score if len(fine) >= 2 else -1.)
    edge = min(top.height_m-out["first_m"], out["last_m"]-top.height_m)
    status = ("height_limit" if edge < 64. else
              "line_limit" if fixed_bias is None and abs(top.bias_px) >= 35. else
              "weak" if top.score < .38 else "ambiguous" if gap < .075 else "ok")
    return dict(**out, status=status, gap=gap, edge_m=edge)


def axes(dense, fixed_bias=None):
    hh = (np.arange(H_MIN, H_MAX+.01, 8.) if dense
          else np.r_[H_MIN, np.arange(-10992., 10993., 16.), H_MAX])
    bb = np.arange(-36., 36.1, 1.5 if dense else 3.) if fixed_bias is None else np.array([fixed_bias])
    return hh, bb


def search(views, strips, *, dense=False, half=11, mode="balanced", fixed_bias=None):
    layers = [st.filtered(1.8, 6.) for st in strips]
    hh, bb = axes(dense, fixed_bias)
    scores = evidence(views, layers, hh, bb, 8., half)
    return ranking(views, strips, scores, hh, bb, mode, fixed_bias)
