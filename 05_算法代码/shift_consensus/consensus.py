"""Deterministic feasible sets for relative line bias from candidate lists.

b + d*x, x in [-1, 1] over a predeclared native-line interval. Every
spatial component has one disjunctive vote. No stochastic interpretation.
"""
from numbers import Integral, Real

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _num(value, name, *, positive=False):
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) or
            not np.isfinite(value) or value < 0 or (positive and not value)):
        raise ValueError("invalid " + name)
    return float(value)


def _array(values, name, *, nan=False):
    a = np.asarray(values)
    if (np.ma.isMaskedArray(values) or a.dtype.kind not in "fiu" or
            np.isinf(a).any() or (not nan and np.isnan(a).any())):
        raise ValueError("invalid " + name)
    return a.astype(float, copy=False)


def _groups(xy, separation):
    # Collapse exact repeats before constructing the sparse adjacency graph.
    unique, inverse = np.unique(xy, axis=0, return_inverse=True)
    if len(unique) > 4096:
        raise ValueError("expected sparse station lists, at most 4096 locations")
    edges = cKDTree(unique).query_pairs(separation, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(unique),)*2)
    count, labels = connected_components(graph, directed=False)
    return count, labels[inverse.ravel()]


def _candidates(q, scores, x, group, limit):
    i, j = np.nonzero(np.isfinite(q) & (np.abs(q) <= limit))
    rows = np.column_stack((group[i], x[i], q[i, j]))
    distinct, index = np.unique(rows, axis=0, return_inverse=True)
    if len(distinct) > 512:
        raise ValueError("at most 512 distinct in-range candidate strips")
    quality = np.full(len(distinct), -np.inf)
    np.maximum.at(quality, index.ravel(), scores[i, j])
    return distinct, quality


def _vertices(bands, bound, drift, width, eps, extra=()):
    # All nonvertical lines have the form b + x*d = c. The remaining
    # sides d = +/-drift are visited separately, including the d=0 case.
    x, q = bands[:, 1:].T
    boundaries = np.vstack((np.column_stack((x, q-width)),
                            np.column_stack((x, q+width)),
                            [[0., -bound], [0., bound]],
                            np.asarray(extra, float).reshape(-1, 2)))
    x, c = np.unique(boundaries, axis=0).T
    if drift == 0:
        b, d = c, np.zeros_like(c)
    else:
        i, j = np.triu_indices(len(c), 1)
        den = x[i]-x[j]
        num = c[i]-c[j]
        ok = (den != 0) & (np.abs(num) <= np.abs(den)*(drift+eps))
        dj = num[ok]/den[ok]
        b = np.concatenate((c+x*drift, c-x*drift, c[i[ok]]-x[i[ok]]*dj))
        d = np.concatenate((np.full_like(c, -drift), np.full_like(c, drift), dj))
    keep = (np.abs(b) <= bound+eps) & (np.abs(d) <= drift+eps)
    return np.column_stack((np.clip(b[keep], -bound, bound),
                            np.clip(d[keep], -drift, drift)))


def _votes(points, bands, scores, width):
    # Sorted by connected component. Empty components add zero votes.
    count = np.zeros(len(points), int)
    quality = np.zeros(len(points))
    if len(bands):
        group, x, q = bands.T
        start = np.r_[0, 1+np.flatnonzero(group[1:] != group[:-1])]
        block = max(1, 262144//len(bands))
        for i in range(0, len(points), block):
            s = slice(i, i+block)
            residual = points[s, 0:1] + points[s, 1:2]*x - q
            value = np.where(np.abs(residual) <= width, scores, -np.inf)
            best = np.maximum.reduceat(value, start, axis=1)
            count[s] = np.isfinite(best).sum(axis=1)
            quality[s] = np.where(np.isfinite(best), best, 0.).sum(axis=1)
    return count, quality


def _max_fit(vertices, counts, quality, bands, scores, width, bound, drift):
    # Exact max-consensus support. Use one high-score inlier per component
    # in a single unconstrained least-squares update if no support is lost.
    candidates = np.flatnonzero(counts == counts.max())
    anchor = candidates[np.argmax(quality[candidates])]
    p = vertices[anchor]
    group, x, q = bands.T
    error = np.abs(p[0]+p[1]*x-q)
    hit = np.flatnonzero(error <= width)
    if not len(hit):
        return p
    order = hit[np.lexsort((error[hit], -scores[hit], group[hit]))]
    ids = order[np.unique(group[order], return_index=True)[1]]
    if drift == 0:
        trial = np.array([np.mean(q[ids]), 0.])
    else:
        design = np.column_stack((np.ones(len(ids)), x[ids]))
        trial = np.linalg.lstsq(design, q[ids], rcond=None)[0]
    if abs(trial[0]) <= bound and abs(trial[1]) <= drift:
        new, ranking = _votes(trial[None], bands, scores, width)
        if new[0] >= counts[anchor] and ranking[0] >= quality[anchor]-1.e-10:
            return trial
    return p


def _ends(bd):
    return np.column_stack((bd[:, 0]-bd[:, 1], bd[:, 0]+bd[:, 1]))


def _radius(ends, envelope):
    return np.max(np.abs(ends[:, :, None]-envelope), axis=(1, 2))


def _choose(inside, baseline, envelope, bound, drift, bands, scores,
            width, eps, need, limit):
    # The midpoint of the endpoint envelope is the unrestricted minimax
    # center. It may be in a hole, so explicitly test support.
    left, right = envelope.mean(axis=1)
    mid = np.array([(left+right)/2, (right-left)/2])
    mid = np.clip(mid, [-bound, -drift], [bound, drift])
    if _votes(mid[None], bands, scores, width+eps)[0][0] >= need:
        return mid
    pool = np.vstack((baseline, inside))
    radius = _radius(_ends(pool), envelope)
    best = pool[radius.argmin()]
    if (radius.min() <= limit or
            np.any(envelope[:, 1]-envelope[:, 0] > 2*limit)):
        return best
    # Seek any *supported* center meeting the tolerance in the endpoint
    # safety box, including vertices created by its four extra sides.
    extra = [(sign, endpoint) for sign, (low, high) in zip((-1, 1), envelope)
             for endpoint in (high-limit, low+limit)]
    more = _vertices(bands, bound, drift, width, eps, extra)
    more = more[_radius(_ends(more), envelope) <= limit]
    count, _ = _votes(more, bands, scores, width+eps)
    if (count >= need).any():
        return more[count >= need][0]
    return best


def support_count(result, offset_px, slope):
    """Scalar membership query. Compare the result with required_support.

    Out-of-prior points receive zero votes. The slope unit is native line
    per native line, and offset_px is the correction at result['at_line'].
    """
    params = _array([offset_px, slope], "offset and slope")
    if params.shape != (2,):
        raise ValueError("expected scalar offset and slope")
    params[1] *= result["half_span"]
    if (abs(params[0]) > result["max_abs"]+result["numerical_pad"] or
            abs(params[1]) > result["max_drift"]+result["numerical_pad"]):
        return 0
    g, x, q = result["bands"].T
    ok = np.abs(params[0]+params[1]*x-q) <= result["width"]+result["numerical_pad"]
    return int(len(np.unique(g[ok])))


def project_bounds(result, lines):
    """Return the exact min/max projections of the feasible set, excluding jitter.

    The projected interval may contain gaps. Use support_count for joint
    parameter membership. Output shape [M,2] for M native line numbers.
    """
    x = (_array(lines, "lines")-result["at_line"])/result["half_span"]
    if x.ndim != 1 or (np.abs(x) > 1+1.e-12).any():
        raise ValueError("expected native lines within line_range")
    vertices = result["vertices_bd"]
    if not len(vertices):
        raise ValueError("empty feasible set or insufficient stations")
    out = np.empty((len(x), 2))
    for i, t in enumerate(x):
        values = vertices[:, 0]+vertices[:, 1]*t
        out[i] = values.min(), values.max()
    return out


def fit_consensus(offsets, scores, lines, xy, *, line_range,
                  max_abs=20., max_drift=2., max_bad=3, min_groups=5,
                  separation=8., localization=0.04, jitter=0.07, limit=0.25):
    """Conservative correction from lists of native-line differences.

    offsets and scores are [N,K] arrays padded with matching NaNs. Scores
    in [-1,1] rank candidates only for the max-consensus baseline. lines is
    [N], xy is [N,2] in any metric units matching separation. The correction
    at line u is offset_px+slope*(u-at_line), added to predicted coordinates.
    max_drift bounds half the total end-to-end change. Use zero for a
    constant model. max_bad counts failed spatial components, not windows.

    Inspect accepted and reason. A finite worst_error applies to the base
    trend only, conditional on the declared domain, localization, jitter
    and maximum number of components lacking any true candidate. Instantaneous
    deviations can cost up to another jitter. No probability is assigned.
    """
    q = _array(offsets, "offsets", nan=True)
    score = _array(scores, "scores", nan=True)
    line = _array(lines, "lines")
    positions = _array(xy, "xy")
    domain = _array(line_range, "line_range")
    if (q.ndim != 2 or q.shape != score.shape or min(q.shape) < 1 or
            line.shape != (len(q),) or positions.shape != (len(q), 2) or
            np.any(np.isnan(score) != np.isnan(q)) or np.any(np.abs(score) > 1)):
        raise ValueError("bad candidate arrays, scores or observation locations")
    if (domain.shape != (2,) or domain[0] >= domain[1] or
            (line < domain[0]).any() or (line > domain[1]).any()):
        raise ValueError("expected observations inside an increasing line_range")
    for name, number, minimum in (("max_bad", max_bad, 0), ("min_groups", min_groups, 1)):
        if isinstance(number, bool) or not isinstance(number, Integral) or number < minimum:
            raise ValueError("invalid "+name)
    max_abs = _num(max_abs, "max_abs", positive=True)
    max_drift = _num(max_drift, "max_drift")
    separation = _num(separation, "separation")
    localization = _num(localization, "localization")
    jitter = _num(jitter, "jitter")
    limit = _num(limit, "limit", positive=True)
    width = localization+jitter
    span = (domain[1]-domain[0])*0.5
    at = domain[0]+span
    if not (0 < span < np.inf and width+max_abs+max_drift < 1.e8):
        raise ValueError("invalid line range or extreme search bounds")
    eps = 128*np.finfo(float).eps*(1+max_abs+max_drift+width)
    groups, labels = _groups(positions, separation)
    need = max(1, int(groups-max_bad))
    bands, scores = _candidates(q, score, (line-at)/span, labels,
                                max_abs+max_drift+width+eps)
    result = dict(accepted=False, reason="insufficient", offset_px=np.nan,
                  slope=np.nan, at_line=at, half_span=span, max_abs=max_abs,
                  max_drift=max_drift, width=width, numerical_pad=eps, jitter=jitter,
                  groups=groups, labels=labels, required_support=need, bands=bands,
                  vertices_bd=np.empty((0, 2)), envelope=np.full((2, 2), np.nan),
                  max_consensus=None, diameter=np.nan, worst_error=np.nan,
                  instantaneous_bound=np.nan, min_bad_for_escape=None)
    if groups < min_groups or groups <= max_bad:
        return result
    vertices = _vertices(bands, max_abs, max_drift, width, eps)
    counts, quality = _votes(vertices, bands, scores, width+eps)
    result["max_support"] = int(counts.max())
    feasible = vertices[counts >= need]
    if not len(feasible):
        result["reason"] = "empty"
        return result
    baseline = _max_fit(vertices, counts, quality, bands, scores, width+eps,
                        max_abs, max_drift)
    result["max_consensus"] = dict(offset_px=float(baseline[0]),
                                   slope=float(baseline[1]/span))
    end = _ends(feasible)
    envelope = np.column_stack((end.min(axis=0), end.max(axis=0)))
    extrema = np.column_stack((end.argmin(axis=0), end.argmax(axis=0)))
    axis = int(np.argmax(envelope[:, 1]-envelope[:, 0]))
    diameter = float(envelope[axis, 1]-envelope[axis, 0])
    result.update(vertices_bd=feasible, envelope=envelope, diameter=diameter,
                  witness_bd=feasible[extrema[axis]], witness_line=float(domain[axis]))
    chosen = _choose(feasible, baseline, envelope, max_abs, max_drift, bands,
                     scores, width, eps, need, limit)
    ends = _ends(chosen[None])
    radius = float(_radius(ends, envelope)[0])
    if radius > limit:
        result["reason"] = "ambiguous" if diameter > 2*limit else "unsupported_center"
        return result
    # Largest support of any point whose full-span error exceeds limit
    # from this chosen model. Every such strip intersection has an extreme
    # point outside the same endpoint tolerance.
    escape = np.max(np.abs(_ends(vertices)-ends), axis=1) > limit
    min_bad = int(groups-counts[escape].max()) if escape.any() else None
    result.update(accepted=True, reason="ok", offset_px=float(chosen[0]),
                  slope=float(chosen[1]/span), worst_error=radius,
                  instantaneous_bound=radius+jitter, min_bad_for_escape=min_bad)
    result["support"] = support_count(result, result["offset_px"], result["slope"])
    return result
