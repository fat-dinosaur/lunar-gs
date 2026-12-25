"""Joint range and cross-parallax search for a bootstrap plane, without elevation priors."""
from dataclasses import asdict, dataclass
import numpy as np

from geometry import build

H_MIN = -11000.
H_MAX = 11000.


@dataclass(frozen=True)
class Peak:
    height_m: float
    bias_px: float
    score: float


def correlation(a, b):
    """ZNCC over the last two axes. Do not reward small or moving overlaps."""
    x = a-a.mean(axis=(-1, -2), keepdims=True)
    y = b-b.mean(axis=(-1, -2), keepdims=True)
    ex = np.sum(x*x, axis=(-1, -2))
    ey = np.sum(y*y, axis=(-1, -2))
    den = np.sqrt(ex*ey)
    num = np.sum(x*y, axis=(-1, -2))
    return np.divide(num, den, where=den > 1e-15,
                     out=np.full(np.broadcast_shapes(den.shape, num.shape), -np.inf, float))


def cube(views, layers, heights, biases, *, pitch, half, chunks=96):
    """At each height warp the same ground points into both cameras.

    Bias is only in camera 1, defined in full native lines. The hypothesis grid
    includes out-of-frame projections; they can never score.
    """
    heights = np.asarray(heights)
    biases = np.asarray(biases)
    s, e = np.mgrid[-half:half+1, -half:half+1]*pitch
    ray = views[0].grid.radial(e, s)
    surface = np.full((len(heights), len(biases)), -np.inf, dtype=float)
    for start in range(0, len(heights), chunks):
        hh = heights[start:start+chunks, None, None]
        uv0, uv1 = (v.project(ray, hh) for v in views)
        ref = layers[0].sample(uv0)
        for j, b in enumerate(biases):
            surface[start:start+len(hh), j] = correlation(ref, layers[1].sample(uv1, b))
    return surface


def peaks(corr, heights, biases, n=5, dh=120., db=12.):
    values = corr.copy()
    found = []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(values), values.shape)
        if not np.isfinite(values[i, j]):
            break
        h, b = heights[i], biases[j]
        found.append(Peak(float(h), float(b), float(values[i, j])))
        values[np.ix_(np.abs(heights-h) < dh, np.abs(biases-b) < db)] = -np.inf
    return found


def quad(f, j, step):
    """One coordinate of a separable peak interpolation, no extrapolation."""
    if 0 < j < len(f)-1:
        a, b, c = map(float, f[j-1:j+2])
        if np.isfinite([a, b, c]).all() and 2*b > a+c and b >= max(a, c):
            return step*.5*(c-a)/(2*b-a-c)
    return 0.


def refine(views, layers, guess, *, fixed_bias=None, span=40., step=2., half=12, pitch=4.):
    heights = guess.height_m+np.arange(-span, span+.001, step)
    heights = heights[(heights >= H_MIN) & (heights <= H_MAX)]
    free = fixed_bias is None
    biases = guess.bias_px+np.arange(-4., 4.01, .5) if free else np.array([fixed_bias])
    corr = cube(views, layers, heights, biases, pitch=pitch, half=half)
    i, j = np.unravel_index(np.argmax(corr), corr.shape)
    if not np.isfinite(corr[i, j]):
        return None
    return Peak(float(heights[i]+quad(corr[:, j], i, step)),
                float(biases[j]+quad(corr[i], j, .5)), float(corr[i, j]))


def cropped(views, strips, h, bias):
    ray = views[0].grid.radial(0., 0.)
    result = []
    for v, layer, b in zip(views, strips, (0., bias)):
        x, y = v.project(ray, h)
        result.append(layer.crop(x, y+b))
    return tuple(result)


def search(views, strips, fixed_bias=None):
    """Keep rival candidates even if the first valid score is near unity."""
    wide = [st.filtered(1.8, 6.) for st in strips]
    heights = np.r_[H_MIN, np.arange(-10992., 10993., 16.), H_MAX]
    biases = np.arange(-36., 36.1, 3.) if fixed_bias is None else np.array([fixed_bias])
    c = cube(views, wide, heights, biases, pitch=8., half=11)
    ok = np.isfinite(c).any(axis=1)
    out = dict(n_heights=int(ok.sum()), n_evaluated=int(np.isfinite(c).sum()))
    if not ok.any():
        return dict(**out, status="no_overlap", coarse=[], refined=[])
    out.update(first_m=float(heights[ok][0]), last_m=float(heights[ok][-1]))
    candidates = peaks(c, heights, biases)
    out["coarse"] = list(map(asdict, candidates))
    fine = []
    for q in candidates:
        small = cropped(views, strips, q.height_m, q.bias_px)
        layers = tuple(st.filtered(.85, 4.) for st in small)
        p = refine(views, layers, q, fixed_bias=fixed_bias)
        if p is not None:
            fine.append(p)
    fine.sort(key=lambda p: -p.score)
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


def solve(cams, lon, lat, strips):
    return search(build(cams, lon, lat), strips)
