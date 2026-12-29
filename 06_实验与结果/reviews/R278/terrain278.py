"""R278 frozen photo-only semantic regions. No image source required.

Example from a caller with this folder on sys.path:
    import terrain278 as t
    region = t.masks("B", valid_left)
    in_both = region["lower"][row, column]
Only integer locations in the original rectified left image are defined.
"""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H, W = 1216, 1936
STATIONS = ("A", "B", "C")
CODES = "UTPX"
U, T, P, X = range(4)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _orient(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _touch(a, b, c, d):
    for coord in (0, 1):
        if (max(a[coord], b[coord]) < min(c[coord], d[coord]) or
                max(c[coord], d[coord]) < min(a[coord], b[coord])):
            return False
    return (_orient(a, b, c)*_orient(a, b, d) <= 0 and
            _orient(c, d, a)*_orient(c, d, b) <= 0)


def _polygon(points, w, h):
    _require(isinstance(points, list) and len(points) >= 3, "polygon length")
    for pair in points:
        _require(isinstance(pair, list) and len(pair) == 2 and
                 all(type(u) is int for u in pair), "expected integer [x,y]")
        _require(0 <= pair[0] <= w and 0 <= pair[1] <= h, "coordinate outside image")
    _require(len(set(map(tuple, points))) == len(points), "repeated vertex")
    edges = list(zip(points, points[1:]+points[:1]))
    for i, (a, b) in enumerate(edges):
        c = points[i-1]
        _require(_orient(c, a, b) != 0 or
                 sum((a[k]-c[k])*(b[k]-a[k]) for k in (0, 1)) > 0, "backtracking")
        for j in range(i+2, len(edges)):
            if i or j != len(edges)-1:
                _require(not _touch(a, b, *edges[j]), f"crossing edges {i},{j} (zero-based)")
    return edges


def raster(polygons, shape=(H, W)):
    """Ordered paint, U by default. First pixel center on/right of each crossing."""
    h, w = shape
    _require(type(h) is int and type(w) is int and min(shape) > 0, "invalid grid")
    _require(isinstance(polygons, list) and len(polygons) > 0, "empty annotation")
    grid = np.full((h, w), U, dtype=np.uint8)
    for idx, entry in enumerate(polygons):
        try:
            _require(isinstance(entry, list) and len(entry) == 2, "expected [code, vertices]")
            tag, points = entry
            _require(type(tag) is str and len(tag) == 1 and tag in CODES, "unknown code")
            crossings = {}
            for (x0, y0), (x1, y1) in _polygon(points, w, h):
                if y1 < y0:
                    x0, y0, x1, y1 = x1, y1, x0, y0
                dy = y1-y0
                for y in range(y0, y1):  # horizontal edges contribute nothing
                    num = (2*x0-1)*dy + (2*(y-y0)+1)*(x1-x0)
                    col = -((-num)//(2*dy))  # ceil(x_crossing - 1/2), exactly
                    crossings.setdefault(y, []).append(col)
            covered = 0
            for row, cols in crossings.items():
                cols.sort()
                _require(len(cols) % 2 == 0, "unpaired crossing")
                for left, right in zip(cols[::2], cols[1::2]):
                    grid[row, left:right] = CODES.index(tag)
                    covered += right-left
            _require(covered > 0, "no center in polygon")
        except ValueError as exc:
            raise ValueError(f"polygon {idx} (zero-based): {exc}") from exc
    return grid


def _unique(pairs):
    _require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def annotation(file):
    data = json.loads(Path(file).read_text("utf-8"), object_pairs_hook=_unique)
    _require(isinstance(data, dict) and set(data) == set(STATIONS), "missing or extra station")
    return data


def labels(station):
    """Two uint8 maps, in frozen order. U=0 T=1 P=2 X=3, no validity masking."""
    _require(station in STATIONS, "expected A, B or C")
    return tuple(raster(annotation(HERE / f"reader{i}.json")[station]) for i in (1, 2))


def _mask(a, shape):
    _require(isinstance(a, np.ndarray) and a.dtype == np.bool_ and
             a.shape == shape and not np.ma.isMaskedArray(a), "expected plain bool grid")
    return a


def combine(first, second, valid_left=None):
    """Label comparison. No hidden resizing, thresholding or morphology."""
    for arr in (first, second):
        _require(isinstance(arr, np.ndarray) and arr.dtype == np.uint8 and
                 not np.ma.isMaskedArray(arr) and arr.ndim == 2 and arr.size > 0 and
                 arr.max() < len(CODES), "invalid label map")
    _require(first.shape == second.shape, "label grids differ")
    domain = (np.ones(first.shape, dtype=bool) if valid_left is None else
              _mask(valid_left, first.shape).copy())
    lower = domain & (first == T) & (second == T)
    upper = domain & ((first == T) | (second == T) | (first == P) | (second == P))
    other = domain & (first == X) & (second == X)
    return {
        "domain": domain,
        "lower": lower,
        "upper": upper,
        "band": upper & ~lower,
        "other": other,
        "unresolved": domain & ~(upper | other),
        "not_excluded": domain & ~other,
        "disagree": domain & (first != second),
        "opposed": domain & (((first == X) & (second == T)) |
                             ((second == X) & (first == T))),
    }


def masks(station, valid_left=None):
    """Nested terrain sets and separate disagreement flags, each [1216,1936]."""
    return combine(*labels(station), valid_left)


def sample(regions, x, y):
    """Lookup by integer column x, row y. No rounding, clipping, or wraparound."""
    x, y = np.asarray(x), np.asarray(y)
    _require(x.dtype.kind in "iu" and y.dtype.kind in "iu" and x.shape == y.shape,
             "supply integer x,y with equal shapes")
    _require(np.all((0 <= x) & (x < W) & (0 <= y) & (y < H)), "index outside frame")
    return {name: _mask(arr, (H, W))[y, x] for name, arr in regions.items()}


def bounds(lower, upper, eligible, success):
    """Sharp conditional bounds for binary outcomes on a fixed eligible set.

    Only for downstream use with predeclared counting units. Does not estimate
    the probability that a human label is correct. No imputations for missing data.
    """
    _require(isinstance(lower, np.ndarray), "lower mask")
    for arr in (lower, upper, eligible, success):
        _mask(arr, lower.shape)
    _require(not np.any(lower & ~upper), "not nested")
    lo, hi = lower & eligible, upper & eligible
    n, m = int(lo.sum()), int(hi.sum())
    a, b = int((lo & success).sum()), int((hi & success).sum())
    total = int((eligible & success).sum())
    if not m:
        rate = (None, None)
    else:
        den_low, den_high = a+m-b, n+b-a
        rate = (a/den_low if den_low else 1., b/den_high if den_high else 0.)
    return {"eligible_n": int(eligible.sum()), "eligible_success_n": total,
            "terrain_n": (n, m), "terrain_success_n": (a, b),
            "success_share_on_terrain": (a/total, b/total) if total else (None, None),
            "rate_given_nonempty_terrain": rate}
