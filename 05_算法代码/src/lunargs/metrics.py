"""Paired terrain evaluation on a frozen support. No fitting, alignment or filling.

All grids must already share coordinates and units. Masks are True for included
samples. Missing measurements are NaN, never zero. See 06_实验与结果/protocols/.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import nan

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class ErrorStats:
    n: int
    bias: float
    mae: float
    rmse: float
    p95_abs: float


@dataclass(frozen=True)
class MethodScore:
    n_valid: int
    coverage: float
    reference_coverage: float
    own: ErrorStats
    common: ErrorStats


@dataclass(frozen=True)
class Comparison:
    n_target: int
    n_reference: int
    n_common: int
    methods: dict[str, MethodScore]


def _array(values: ArrayLike) -> np.ndarray:
    if np.ma.isMaskedArray(values):
        raise ValueError("pass explicit validity masks, not masked arrays")
    return np.asarray(values)


def _values(values: ArrayLike) -> NDArray[np.float64]:
    a = _array(values)
    if a.ndim == 0 or a.dtype.kind not in "iuf":
        raise ValueError("expected an array of real numbers")
    return a.astype(np.float64, copy=False)


def _mask(values: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    mask = _array(values)
    if mask.dtype.kind != "b" or mask.shape != shape:
        raise ValueError("mask must be boolean with exactly the data shape")
    return mask


def _ratio(n: int, total: int) -> float:
    return n / total if total else nan


def _prepare(reference, predictions, target, reference_valid, valid):
    """Build per-method domains separately from the reference-valid domain."""
    ref = _values(reference)
    area = _mask(target, ref.shape)
    check = area & np.isfinite(ref)
    if reference_valid is not None:
        check &= _mask(reference_valid, ref.shape)
    if not predictions or any(not isinstance(k, str) or not k.strip() for k in predictions):
        raise ValueError("provide at least one named prediction")
    if valid is not None and valid.keys() != predictions.keys():
        raise ValueError("valid must have the same keys as predictions")
    grids, domains = {}, {}
    common = check.copy()
    for name, values in predictions.items():
        grid = _values(values)
        if grid.shape != ref.shape:
            raise ValueError("prediction and reference shapes differ")
        domain = area & np.isfinite(grid)
        if valid is not None:
            domain &= _mask(valid[name], ref.shape)
        grids[name], domains[name] = grid, domain
        common &= domain
    return ref, grids, area, check, domains, common


def _errors(pred, ref, use) -> ErrorStats:
    e = pred[use] - ref[use]
    if not e.size:
        return ErrorStats(0, nan, nan, nan, nan)
    absolute = np.abs(e)
    return ErrorStats(
        e.size, float(e.mean()), float(absolute.mean()),
        float(np.sqrt(np.mean(e**2))), float(np.quantile(absolute, 0.95)),
    )


def compare_surfaces(
    reference: ArrayLike,
    predictions: Mapping[str, ArrayLike],
    *,
    target: ArrayLike,
    reference_valid: ArrayLike | None = None,
    valid: Mapping[str, ArrayLike] | None = None,
) -> Comparison:
    """Score predictions minus reference on common and individual supports.

    Coverage is a fraction of the fixed target, including reference holes.
    Reference coverage is conditional on valid reference. Use common errors
    to compare methods. Empty denominators and undefined errors give NaN.
    """
    ref, grids, area, check, domains, common = _prepare(
        reference, predictions, target, reference_valid, valid
    )
    n_target, n_reference = np.count_nonzero(area), np.count_nonzero(check)
    scores = {}
    for name, pred in grids.items():
        n = np.count_nonzero(domains[name])
        own = _errors(pred, ref, domains[name] & check)
        scores[name] = MethodScore(
            n, _ratio(n, n_target), _ratio(own.n, n_reference),
            own, _errors(pred, ref, common),
        )
    return Comparison(n_target, n_reference, np.count_nonzero(common), scores)


def slope_support(mask: ArrayLike) -> NDArray[np.bool_]:
    """2-D centres with all four axial neighbours present, excluding edges."""
    m = _array(mask)
    if m.ndim != 2 or m.dtype.kind != "b":
        raise ValueError("expected a 2-D boolean mask")
    out = np.zeros_like(m)
    out[1:-1, 1:-1] = (
        m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1]
        & m[1:-1, :-2] & m[1:-1, 2:]
    )
    return out


def _check_spacing(dx_m: float, dy_m: float) -> None:
    if not np.isfinite([dx_m, dy_m]).all() or min(dx_m, dy_m) <= 0:
        raise ValueError("grid spacing must be finite and positive")


def slope_degrees(
    elevation_m: ArrayLike, *, dx_m: float, dy_m: float, valid: ArrayLike
) -> NDArray[np.float64]:
    """Slope magnitude in degrees on an orthogonal grid. Include target in valid."""
    _check_spacing(dx_m, dy_m)
    z = _values(elevation_m)
    use = slope_support(_mask(valid, z.shape) & np.isfinite(z))
    row, col = np.nonzero(use)
    gx = (z[row, col + 1] - z[row, col - 1]) / (2 * dx_m)
    gy = (z[row + 1, col] - z[row - 1, col]) / (2 * dy_m)
    out = np.full_like(z, nan)
    out[use] = np.degrees(np.arctan(np.hypot(gx, gy)))
    return out


@dataclass(frozen=True)
class CraterComparison:
    status: str
    n_floor_target: int
    n_floor_common: int
    n_rim_target: int
    n_rim_common: int
    rim_sector_counts: tuple[int, ...]
    reference_depth_m: float
    depths_m: dict[str, float]
    errors_m: dict[str, float]


def compare_crater_depths(
    reference: ArrayLike,
    predictions: Mapping[str, ArrayLike],
    *,
    target: ArrayLike,
    center_rc: tuple[float, float],
    radius_m: float,
    dx_m: float,
    dy_m: float,
    reference_valid: ArrayLike | None = None,
    valid: Mapping[str, ArrayLike] | None = None,
    floor_fraction: float = 0.20,
    rim_band: tuple[float, float] = (0.90, 1.10),
) -> CraterComparison:
    """Compare median rim minus median floor on a shared, fixed footprint.

    Pixel centres have zero-based row/column indices. Check full inclusion,
    >=80% common support in both zones, >=9 floor samples and >=3 per rim
    octant. Failures retain counts but return NaN depths for all surfaces.
    """
    ref, grids, area, _, _, common = _prepare(
        reference, predictions, target, reference_valid, valid
    )
    _check_spacing(dx_m, dy_m)
    r0, c0 = center_rc
    inner, outer = rim_band
    geometry = [r0, c0, radius_m, floor_fraction, inner, outer]
    if ref.ndim != 2 or not np.isfinite(geometry).all():
        raise ValueError("expected a 2-D grid and finite crater geometry")
    if radius_m <= 0 or not 0 < floor_fraction < inner < outer:
        raise ValueError("invalid radius or overlapping crater zones")

    rows, cols = ref.shape
    y = (np.arange(rows)[:, None] - r0) * dy_m
    x = (np.arange(cols) - c0) * dx_m
    rho = np.hypot(x, y) / radius_m
    floor = rho <= floor_fraction
    rim = (rho >= inner) & (rho <= outer)
    bottom, edge = floor & common, rim & common
    nf, nr = np.count_nonzero(floor & area), np.count_nonzero(rim & area)
    kf, kr = np.count_nonzero(bottom), np.count_nonzero(edge)
    # Angles increase clockwise from +column in image coordinates.
    i, j = np.nonzero(edge)
    theta = np.arctan2(y[i, 0], x[j]) % (2 * np.pi)
    sectors = np.floor(theta * (4 / np.pi)).astype(int) % 8
    counts = tuple(np.bincount(sectors, minlength=8).tolist())
    margin = min(
        (r0 + 0.5) * dy_m, (rows - 0.5 - r0) * dy_m,
        (c0 + 0.5) * dx_m, (cols - 0.5 - c0) * dx_m,
    )
    if margin < outer * radius_m or np.any((floor | rim) & ~area):
        status = "clipped"
    elif not nf or not nr:
        status = "empty_zone"
    elif kf / nf < 0.80 or kr / nr < 0.80:
        status = "low_coverage"
    elif kf < 9 or min(counts) < 3:
        status = "sparse"
    else:
        status = "ok"

    def depth(z):
        if status != "ok":
            return nan
        return float(np.median(z[edge]) - np.median(z[bottom]))

    reference_depth = depth(ref)
    depths = {name: depth(z) for name, z in grids.items()}
    errors = {name: d - reference_depth for name, d in depths.items()}
    return CraterComparison(status, nf, kf, nr, kr, counts, reference_depth, depths, errors)


def _group_ids(ids: Sequence[str | int]) -> np.ndarray:
    """Reject missing, mixed or ambiguous labels before NumPy can coerce them."""
    if isinstance(ids, (str, bytes)) or np.ma.isMaskedArray(ids):
        raise ValueError("expected an unmasked sequence of group IDs")
    labels = np.asarray(ids, dtype=object)
    if labels.ndim != 1:
        raise ValueError("expected a 1-D sequence of group IDs")
    # A mixed NumPy string array may have already turned a missing ID into "nan".
    missing = {"", "nan", "none", "null", "<na>"}
    if all(
        isinstance(k, str) and k == k.strip() and k.casefold() not in missing
        for k in labels
    ):
        return labels
    if all(isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in labels):
        return labels
    raise ValueError("use nonblank string IDs or integer IDs consistently")


def check_disjoint_groups(
    *, fit: Sequence[str], validation: Sequence[str], test: Sequence[str]
) -> None:
    """Reject overlap of canonical source group IDs, including indirect inputs."""
    seen = set()
    for role, group in (("fit", fit), ("validation", validation), ("test", test)):
        ids = set(_group_ids(group))
        if not all(isinstance(k, str) for k in ids):
            raise ValueError("split IDs must be canonical strings")
        if role == "test" and not ids:
            raise ValueError("test groups cannot be empty")
        if ids & seen:
            raise ValueError(f"source group reused across splits in {role}")
        seen.update(ids)


@dataclass(frozen=True)
class ClusterDifference:
    n_rows: int
    n_pairs: int
    n_clusters_total: int
    n_clusters: int
    delta: float
    low: float
    high: float


def paired_cluster_bootstrap(
    baseline: ArrayLike,
    candidate: ArrayLike,
    cluster_ids: Sequence[str | int],
    *,
    n_boot: int = 10_000,
    seed: int = 606,
    confidence: float = 0.95,
) -> ClusterDifference:
    """Equal-weight mean of within-cluster mean differences (candidate - baseline).

    Rows must be matched beforehand. Keep finite pairs only. Resample whole
    clusters with replacement. Percentile limits need at least two clusters.
    """
    a, b = _values(baseline), _values(candidate)
    groups = _group_ids(cluster_ids)
    if a.shape != b.shape or groups.shape != a.shape:
        raise ValueError("paired inputs and IDs must have identical 1-D shapes")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 2 or not 0 < confidence < 1:
        raise ValueError("require n_boot >= 2 and 0 < confidence < 1")
    paired = np.isfinite(a) & np.isfinite(b)
    labels, index = np.unique(groups, return_inverse=True)
    index = index[paired]
    counts = np.bincount(index, minlength=labels.size)
    sums = np.bincount(index, weights=b[paired] - a[paired], minlength=labels.size)
    observed = counts > 0
    means = sums[observed] / counts[observed]
    k = means.size
    delta = float(means.mean()) if k else nan
    low = high = nan
    if k >= 2:
        rng = np.random.default_rng(seed)
        draws = np.empty(n_boot)
        batch = max(1, 500_000 // k)
        for start in range(0, n_boot, batch):
            part = draws[start:start + batch]
            part[:] = rng.choice(means, size=(part.size, k), replace=True).mean(axis=1)
        tail = (1 - confidence) / 2
        low, high = np.quantile(draws, [tail, 1 - tail])
    return ClusterDifference(a.size, index.size, labels.size, k, delta, float(low), float(high))
