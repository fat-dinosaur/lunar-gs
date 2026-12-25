"""TR01. Pure scoring of E007 records supplied in memory. No data reader."""

import builtins
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from math import asin, cos, fsum, inf, isfinite, nextafter, radians, sin, sqrt
from numbers import Integral, Real
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

__all__ = ["sensitivity"]
_DAYS = {"20080312": 53, "20080629": 53, "20080326": 48}
_METHODS = ("inverse", "stereo", "prior", "joint")
_HEIGHTS = ("reference", "gs", *_METHODS)
_Q = {"0.5": Fraction(1, 2), "1": Fraction(1)}
_CS = {"5,1": (5, 1), "5,5": (5, 5), "20,1": (20, 1), "20,5": (20, 5)}
_PINS = {
    "cross_track/geometry.py": "f8061454c6707db989e05cd9b3def71f048899b88cc85cd21273df0576235774",
    "cross_track/score.py": "b73f9201534d3fed5ffd74153b70c68302d36b62aa843750b50a9d76788d954f",
    "quantized_paths/paired.py": "2e748085cce8579719bc5fa83e5d8a81467229a5d589616fe2938e47c170afee",
    "shift_nuisance/shift.py": "51e306ef5f47e605986c6249d74303bcdc8ed478e73d38bf194eaa6929ed395a",
}


@lru_cache(maxsize=1)
def _modules():
    """Use pinned files and a module-local importer. No sys.path/modules edits."""
    tree = Path(__file__).resolve().parents[2]
    root = tree.parents[2] if tree.parent.name == "worktrees" else tree

    def load(name, geometry=None):
        path = root / "01_基础知识" / name
        source = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(source).hexdigest() != _PINS[name]:
            raise RuntimeError(f"TR01 scoring source changed: {name}")

        def route(target, globals=None, locals=None, fromlist=(), level=0):
            if target == "geometry" and level == 0 and geometry is not None:
                return geometry
            return builtins.__import__(target, globals, locals, fromlist, level)

        m = ModuleType("_tr01_" + path.stem)
        m.__file__ = str(path)
        m.__dict__["__builtins__"] = {**vars(builtins), "__import__": route}
        exec(compile(source, str(path), "exec", dont_inherit=True), m.__dict__)
        return m

    geo = load("cross_track/geometry.py")
    ct = load("cross_track/score.py", geo)
    if ct.chords is not geo.chords:
        raise RuntimeError("cross-track geometry not isolated")
    return load("quantized_paths/paired.py"), load("shift_nuisance/shift.py"), geo, ct


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("use finite numbers and None for unavailable heights")
    return Fraction(str(x))


def _groups(records):
    if not isinstance(records, list):
        raise TypeError("records must be a list of dicts")
    days = {day: [] for day in _DAYS}
    last = None
    for rec in records:
        if not isinstance(rec, dict) or not all(
            k in rec for k in ("day", "row", "lat", "lon", "edge_ok", *_HEIGHTS)
        ):
            raise ValueError("missing required record fields")
        day = rec["day"]
        if isinstance(day, str) and len(day) == 10 and day[4] == day[7] == "-":
            day = day.replace("-", "")
        if not isinstance(day, str) or day not in days:
            raise ValueError("unexpected E007 day")
        row = rec["row"]
        if isinstance(row, bool) or not isinstance(row, Integral):
            raise ValueError("row must be an integer")
        chunk = days[day]
        if chunk and (day != last or row <= chunk[-1]["row"]):
            raise ValueError("keep contiguous day blocks and strictly increasing row numbers")
        last = day
        lat, lon = map(lambda z: float(_number(z)), (rec["lat"], rec["lon"]))
        if abs(lat) > 90 or not -180 <= lon <= 360:
            raise ValueError("invalid latitude or longitude in degrees")
        entry = {k: None if rec[k] is None else _number(rec[k]) for k in _HEIGHTS}
        if not isinstance(rec["edge_ok"], (bool, np.bool_)):
            raise ValueError("edge_ok must be boolean")
        chunk.append(dict(entry, row=int(row), lat=lat, lon=lon, edge_ok=bool(rec["edge_ok"])))
    if any(len(days[d]) not in (0, n) for d, n in _DAYS.items()):
        raise ValueError("expected 53/53/48 original slots, use None without deleting rows")
    if any(rows and rows[-1]["edge_ok"] for rows in days.values()):
        raise ValueError("last edge_ok of each passage must be False")
    return days


def _geometry(rows):
    lat = [radians(p["lat"]) for p in rows]
    lon = [radians(p["lon"]) for p in rows]
    length = [0.0]
    for i in range(1, len(rows)):
        a = (
            sin((lat[i] - lat[i - 1]) / 2) ** 2
            + cos(lat[i]) * cos(lat[i - 1]) * sin((lon[i] - lon[i - 1]) / 2) ** 2
        )
        length.append(length[-1] + 2 * 1737.4 * asin(sqrt(min(1.0, a))))
    if not length[-1] > 0:
        raise ValueError("zero along-track span")
    x = [Fraction(str(2 * t / length[-1] - 1)) for t in length]
    # Centred northing in km. Only differences enter CT01.
    north = 1737.4 * (np.array(lat) - lat[0])
    consecutive = [a["edge_ok"] and b["row"] == a["row"] + 1 for a, b in zip(rows, rows[1:])]
    return x, north, consecutive


def _out(q, sign):
    v = float(q)
    return nextafter(v, sign * inf) if sign * (Fraction(v) - q) < 0 else v


def _missing(n, total, reason):
    return dict(status="missing", n=n, total=total, reason=reason)


def _mae(a, b, y, ids, edge):
    def delta(values, i):
        r = values[i] - y[i]
        return values[i + 1] - y[i + 1] - r if edge else r

    return [sum(abs(delta(v, i)) for i in ids) / len(ids) for v in (a, b)]


def _day_mae(a, b, y, valid, x, consecutive, kind, primary, qp, sn):
    edge = kind == "edge"
    mask = (
        [link and valid[i] and valid[i + 1] for i, link in enumerate(consecutive)]
        if edge
        else valid
    )
    ids = [i for i, keep in enumerate(mask) if keep]
    if not ids:
        return _missing(0, len(mask), "no_common_" + kind)
    ga, cb = _mae(a, b, y, ids, edge)
    quant = {}
    for key, u in _Q.items():
        z = qp.paired(a, b, y, u, kind=kind, edges=consecutive if edge else None, valid=valid)
        if z.count != len(ids) or z.exact[1] != cb - ga:
            raise ArithmeticError("QP01 support or sign mismatch")
        quant[key] = (z.exact[0], z.exact[2])
    result = dict(
        status="ok",
        n=len(ids),
        total=len(mask),
        gs_mae_m=ga,
        control_mae_m=cb,
        gap_m=cb - ga,
        quantization_m=quant,
    )
    if primary:
        # The zero placeholders are excluded by the fixed point/edge masks.
        opts = {"edges": mask} if edge else {"weights": [int(v) for v in valid]}
        clean = [[v if keep else 0 for v, keep in zip(values, valid)] for values in (a, b, y)]
        affine = {}
        for key, (c, s) in _CS.items():
            if edge and c == 20:
                affine[key] = affine[f"5,{s}"]
                continue
            t = sn.track(*clean, x, C=c, S=s, **opts)
            z = t.bounds()
            if t.n != len(ids) or z.nominal != cb - ga or not z.lower <= z.nominal <= z.upper:
                raise ArithmeticError("SN01 support or sign mismatch")
            affine[key] = (z.lower, z.upper)
        result["affine_m"] = affine
    return result


def _chord(a, b, y, valid, north, geo, ct):
    order = np.argsort(north, kind="stable")
    s = north[order]
    if np.any(np.diff(s) <= 0):
        return _missing(0, 0, "nonunique_northing")
    mask = np.array(valid, dtype=bool)[order]
    # Guard empty triple sets before CT01 stacks its design matrix.
    if not any(all(np.min(abs(s - t - h)) <= 0.9 for h in (-6.0, 6.0)) for t in s):
        return _missing(0, 0, "no_geometric_chords")
    _, idx = geo.chords(s, H=6.0)
    good = np.all(mask[idx], axis=1)
    n, total = int(good.sum()), len(idx)
    if n < max(8, 0.75 * total) or np.ptp(s[idx[good, 1]]) < 12:
        return _missing(n, total, "insufficient_CT01_support")
    matrix, _ = ct.design(SimpleNamespace(north=s), mask, H=6.0)
    active = order[mask]

    # Residuals first; no artificial east shifts, no fitting to the reference.
    def mse(values):
        errors = np.array([float(values[i] - y[i]) for i in active])
        d = matrix[:, mask] @ errors
        return fsum(float(v) ** 2 for v in d) / len(d)

    ga, cb = mse(a), mse(b)
    return dict(status="ok", n=n, total=total, gs_mse_m2=ga, control_mse_m2=cb, gap_m2=cb - ga)


def _collect(by_day):
    rows = list(by_day.values())
    missing = [day for day, z in by_day.items() if z["status"] == "missing"]
    n, total = sum(z["n"] for z in rows), sum(z["total"] for z in rows)
    if missing:
        avg = _missing(n, total, "incomplete_passes")
        avg["missing_days"] = missing
    else:
        avg = dict(status="ok", n=n, total=total)
        for key in (
            "gs_mae_m",
            "control_mae_m",
            "gap_m",
            "gs_mse_m2",
            "control_mse_m2",
            "gap_m2",
        ):
            if key in rows[0]:
                avg[key] = sum(z[key] for z in rows) / 3
        for field in ("quantization_m", "affine_m"):
            if field in rows[0]:
                avg[field] = {
                    k: tuple(sum(z[field][k][i] for z in rows) / 3 for i in (0, 1))
                    for k in rows[0][field]
                }
    if any("eligible" in z for z in rows):
        avg["eligible"] = sum(z.get("eligible", 0) for z in rows)
    for row in [*rows, avg]:
        for key in ("gs_mae_m", "control_mae_m", "gap_m"):
            if key in row:
                row[key] = float(row[key])
        for field in ("quantization_m", "affine_m"):
            if field in row:
                row[field] = {k: [_out(l, -1), _out(h, 1)] for k, (l, h) in row[field].items()}
        if "gs_mse_m2" in row:
            row["gs_rmse_m"] = sqrt(row["gs_mse_m2"])
            row["control_rmse_m"] = sqrt(row["control_mse_m2"])
            if not all(isfinite(row[k]) for k in ("gs_mse_m2", "control_mse_m2", "gap_m2")):
                raise ArithmeticError("nonfinite chord score")
    return dict(by_day=by_day, equal_pass=avg)


def sensitivity(records):
    """Return JSON-ready TR01 summaries only, with positive gaps favouring gs.

    Each dict has day, row, lat, lon, reference, gs, inverse, stereo, prior,
    joint, edge_ok. Heights in metres or None. Original alignment is mandatory.
    edge_ok is a bool for the edge to the next original row. Last flag False.
    It never gates point scores or the prespecified CT01 triples.
    """
    days = _groups(records)
    qp, sn, geo, ct = _modules()
    grids = {day: _geometry(rows) for day, rows in days.items() if rows}
    output = {}
    for method in _METHODS:
        primary = method == "inverse"
        scores = {"point": {}, "edge": {}}
        if primary:
            scores["chord_6km"] = {}
        for day, rows in days.items():
            if not rows:
                for kind, passes in scores.items():
                    total = None if kind == "chord_6km" else _DAYS[day] - int(kind == "edge")
                    passes[day] = _missing(0, total or 0, "absent_pass")
                    if kind == "edge":
                        passes[day]["eligible"] = 0
                continue
            x, north, links = grids[day]
            a, b, y = ([row[k] for row in rows] for k in ("gs", method, "reference"))
            good = [all(z is not None for z in rec) for rec in zip(a, b, y)]
            for kind in ("point", "edge"):
                scores[kind][day] = _day_mae(a, b, y, good, x, links, kind, primary, qp, sn)
            scores["edge"][day]["eligible"] = sum(links)
            if primary:
                scores["chord_6km"][day] = _chord(a, b, y, good, north, geo, ct)
        output[method] = {key: _collect(value) for key, value in scores.items()}
    return dict(
        schema="TR01",
        gap="control_minus_gs",
        affine_key="offset_m,half_drift_m",
        comparisons=output,
    )
