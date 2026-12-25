"""Sparse shape rows. Indices are row-major, horizontal distances in cells."""

from collections import Counter
from fractions import Fraction
from numbers import Integral


def _index(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("expected a nonnegative integer index")
    return int(value)


def _size(height, width):
    h, w = _index(height), _index(width)
    if not h or not w:
        raise ValueError("empty grid")
    return h, w


def contrast(outer, inner):
    """Difference of two means. Overlap and repeated indices count with multiplicity."""
    row = Counter()
    for sign, region in ((1, outer), (-1, inner)):
        ids = [_index(i) for i in region]
        if not ids:
            raise ValueError("both regions must have samples")
        w = Fraction(sign, len(ids))
        for i in ids:
            row[i] += w
    return {i: w for i, w in row.items() if w}


def rings(height, width, center, radii=(3, 11, 13), metric="euclidean"):
    """Outer annulus [b,c] minus disk [0,a]. Intersect both with the actual grid."""
    h, w = _size(height, width)
    r, s = map(_index, center)
    a, b, c = map(_index, radii)
    if r >= h or s >= w or b > c:
        raise ValueError("invalid center or annulus")
    if metric not in ("chebyshev", "euclidean", "floor_euclidean"):
        raise ValueError("unknown ring metric")
    inner, outer = [], []
    for i in range(h * w):
        dr, ds = abs(i // w - r), abs(i % w - s)
        if metric == "chebyshev":
            inside = max(dr, ds) <= a
            outside = b <= max(dr, ds) <= c
        else:
            d2 = dr * dr + ds * ds
            if metric == "euclidean":
                inside = d2 <= a * a
                outside = b * b <= d2 <= c * c
            else:
                inside = d2 < (a + 1) ** 2
                outside = b * b <= d2 < (c + 1) ** 2
        if inside:
            inner.append(i)
        if outside:
            outer.append(i)
    return contrast(outer, inner)


def grid_edges(height, width):
    """All within-grid forward horizontal and vertical differences. No wrap."""
    h, w = _size(height, width)
    edges = []
    for i in range(h * w):
        if i % w < w - 1:
            edges.append({i: -1, i + 1: 1})
        if i + w < h * w:
            edges.append({i: -1, i + w: 1})
    return edges
