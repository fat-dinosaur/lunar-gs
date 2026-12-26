"""Ten-contrast continuous horizontal stress, on common only. No NPZ access."""
from collections import defaultdict
from collections.abc import Mapping
from fractions import Fraction as F
from types import FunctionType

import numpy as np

from eimmart_image import contract as image
from eimmart_score import METHODS, ORBITS, PAIRINGS, horizontal_plan
from eimmart_score.population import require
from jackson_shift import bounds as calc, inputs as legacy, score as reduction
from .inputs import digest, eligibility, normalize

PAIRS = tuple((METHODS.index(a), METHODS.index(b)) for _, a, b in PAIRINGS)
LEFT, RIGHT = np.array(PAIRS).T
KEYS = tuple(f"{i:03d}" for i in range(1, 365))
FIELDS = reduction.LABELS
RADII = (3, 6)


def array_hash(a):
    return digest(image.encode([a.dtype.str, list(a.shape)])+a.tobytes(order="C"))


def _arrays(tables, key, record, keys):
    """Replacement for the old disk reader, with the identical array commitment."""
    block = tables[key]
    require(isinstance(block, Mapping) and set(block) == {"key", "axis_m", "disc_m", "full"},
            "wrong table fields")
    data = {k: block[k] for k in block}
    require(all(type(a) is np.ndarray and not a.dtype.hasobject for a in data.values()),
            "ordinary arrays only")
    k, x, z, full = (data[name] for name in ("key", "axis_m", "disc_m", "full"))
    n = len(keys)
    require(k.shape == (n,) and k.dtype.kind == "U" and k.tolist() == keys
            and x.dtype == np.float64 and np.array_equal(x, legacy.AXIS)
            and z.shape == (n, 10, 17, 17) and z.dtype == np.float64
            and full.shape == (n, 17, 17) and full.dtype == np.bool_
            and np.where(full[:, None], np.isfinite(z), np.isnan(z)).all(),
            "pressure axes, dimensions, order or missingness")
    require({k: array_hash(v) for k, v in data.items()} == record["arrays"], "array hash")
    return z.reshape(n, 10, -1), full.reshape(n, -1)


def _local(fn, **bindings):
    """Do not change the E014 modules. Each arithmetic function has its own namespace."""
    return FunctionType(fn.__code__, {**fn.__globals__, **bindings}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def envelope(g, residual, weights, allowance):
    """E014 triangle remainder with the fixed width seven generalized to ten."""
    t, k = g.tri, len(PAIRS)
    defect = np.zeros((2, len(t), k))
    cap = np.zeros((len(t), k))
    if not len(weights):
        return np.zeros((len(t), 3, k)), defect, cap
    require(np.isfinite(residual[:, :, np.unique(t)]).all() and np.isfinite(allowance).all()
            and (allowance >= 0).all(), "bad core")
    risk = np.einsum("e,emk->km", weights, calc.loss(residual))
    vertex = (risk[:, LEFT]-risk[:, RIGHT])[t]
    folds = {m: calc._folds(residual[:, m], t) for m in set(LEFT) | set(RIGHT)}
    for j, (a, b) in enumerate(PAIRS):
        x, y = residual[:, a], residual[:, b]
        hp, hn = folds[a]
        kp, kn = folds[b]
        d = np.minimum(calc._peak(x-y, t), calc._peak(x+y, t))
        eta = (allowance[:, a]+allowance[:, b])[:, None]
        defect[0, :, j] = weights @ (np.minimum(hp+kn, 2*d)+eta)
        defect[1, :, j] = weights @ (np.minimum(hn+kp, 2*d)+eta)
        cap[:, j] = weights @ np.minimum(calc.CAP, d+eta)
    return vertex, defect, cap


# Inherit the frozen masks, nominal overwrite, roundoff, triangle combination,
# finite witnesses and shared-vs-independent orbit logic, but never E014 data.
_track = _local(legacy.track, _read=_arrays)
_one = _local(reduction._one_track, LEFT=LEFT, RIGHT=RIGHT, envelope=envelope)
_nodes = _local(calc.node_extrema, PAIRS=PAIRS)
_aggregate = _local(reduction._aggregate, LEFT=LEFT, RIGHT=RIGHT, node_extrema=_nodes)


def _shift(rows, records, refs, tables):
    require(isinstance(tables, Mapping) and len(tables) == len(KEYS)
            and set(tables) == set(KEYS), "expected all 364 pressure tables")
    plan = horizontal_plan(rows, records)
    groups = defaultdict(list)
    for row in rows:
        groups[row["binding"]["position"]["orbit"]].append(row)
    items = {r: [] for r in RADII}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for orbit in ORBITS:
            track = _track(tables, groups[orbit], refs)
            for r in RADII:
                items[r].append(_one(track, r))
            del track
    out = dict(schema="E022.aperture_shift.1", mask="common", diameter_m=5, cap_m=5,
               orbits=list(ORBITS), methods=list(METHODS), weight_fields=list(FIELDS),
               contrasts=[[a, b] for _, a, b in PAIRINGS], anchors=plan["contrasts"],
               axes=plan["axes"], axis_m=plan["axis_m"],
               node_index="17*row_south+column_east", computed_displaced_bounds=True, radii={})
    for r in RADII:
        base, part = _aggregate(items[r], r)
        if "nominal" in out:
            require(out["nominal"] == base, "nominal changed with radius")
        out["nominal"], out["radii"][str(r)] = base, part
        for field, expected in plan["radii"][str(r)].items():
            i = FIELDS.index(field)
            require((part["support_counts"][i], part["weight_exact"][i]) ==
                    (expected["count"], expected["mass"]), "nominal pressure plan mismatch")
            for j, item in enumerate(items[r]):
                require(int(item.counts[i]) == expected["by_orbit_count"][j]
                        and item.mass[i] == F(expected["by_orbit_numerator"][j],
                                             plan["weights_denominator"]), "track plan mismatch")
        for x, anchor in zip(base["gain_m"], out["anchors"], strict=True):
            require(abs(x-float(F(anchor["exact_gain_m"]))) <= part["roundoff_m"],
                    "zero node inconsistent with common D5")
    return out


def shift_summary(rows, records, tables_by_station):
    eligibility(rows)
    records, refs, _ = normalize(rows, records)
    return _shift(rows, records, refs, tables_by_station)
