"""SP01. E008 same-frame, track-shared pointing sensitivity. No data I/O."""
import builtins
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np

AXIS = tuple(0.75 * i for i in range(-8, 9))
WINDOWS = {3: (4, 13), 6: (0, 17)}
METHODS = ["plane", "stereo", "prior", "gs", "inverse", "joint"]
PAIR = [4, 3]
GEOMETRY = "078e2c44ea7a2008edee9aa49389a6a8c983a8d830c326bd108dcb969fc6b0fa"
BUDGET = 512
TOL = 1e-5


def _engine():
    """Load only the two pinned public modules. No sys.path/sys.modules changes."""
    tree = Path(__file__).resolve().parents[2]
    if tree.parent.parts[-2:] == ("local", "worktrees"):
        tree = tree.parents[2]
    base = tree / "04_月球数据" / "beam_shift"

    def load(name, digest):
        path = base / (name + ".py")
        source = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != digest:
            raise ImportError("SP01 requires the registered beam_shift sources")
        module = ModuleType("_sp01." + name)
        module.__file__ = str(path)
        module.__builtins__ = dict(vars(builtins), __import__=local_import)
        exec(compile(source, str(path), "exec", dont_inherit=True), vars(module))
        return module

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 1 and name == "branch":
            return branch
        return builtins.__import__(name, globals, locals, fromlist, level)

    branch = load("branch", "69f46494c2e640e767e848072ad89f1e7a6abfb024c14ded9ca1543c35c167c1")
    return load("table", "3a1669e64ac15054c46cfaf09eae989420a32ac48a22ea8d25015fb18d819ca8").ShiftTable


ShiftTable = _engine()


class _Edge(NamedTuple):
    weight: Fraction
    frame: int
    a: dict
    b: dict
    za: np.ndarray
    zb: np.ndarray
    ref: float | None


def _require(ok):
    if not ok:
        raise ValueError("SP01 input violates E008 geometry, receipt or array contract")


def _encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
            + "\n").encode()


def _identity(a):
    h = hashlib.sha256(_encode([a.dtype.str, list(a.shape)]))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _number(v):
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _vector(v):
    return isinstance(v, list) and len(v) == 6 and all(map(_number, v))


def _spot(s, z, full):
    common = s["common"]
    nominal = common["disc_m"]
    _require(common["disc_full"] is bool(full[8, 8]))
    if full[8, 8]:
        _require(_vector(nominal) and np.max(abs(z[:, 8, 8] - nominal)) <= 1e-6)
    else:
        _require(nominal == [None] * 6)
    for r, (u, v) in WINDOWS.items():
        p = s["pressure"][str(r)]
        n = int(full[u:v, u:v].sum())
        _require(p["slice"] == [u, v] and p["nodes_full"] == n
                 and type(p["box_full"]) is bool and type(p["circle_full"]) is bool)
        if p["box_full"]:
            _require(p["circle_full"] and n == (v-u)**2)
        for field in ("interpolation_m", "numerical_m"):
            a = p[field]
            _require((_vector(a) and min(a) >= 0.) if p["box_full"] else a is None)
    _require(not s["pressure"]["6"]["box_full"] or s["pressure"]["3"]["box_full"])


def _station(row, pack, key, job):
    b = row["binding"]
    p = b["position"]
    keys = p["point_keys"]
    _require(b["schema"] == "E008.image-only.1" and b["role"] == "evaluation"
             and b["job_sha256"] == job and b["methods"] == METHODS
             and b["masks"] == ["common", "fixed"] and b["axes"] == ["south", "east"]
             and b["height_unit"] == "m" and b["reference_radius_m"] == 1737400
             and b["kernel"] == "P1-uniform-disc" and b["diameter_m"] == 5.
             and b["pressure_radii_m"] == [3, 6] and b["pressure_axis_m"] == list(AXIS)
             and row["signature"] == hashlib.sha256(_encode(b)).hexdigest())
    _require(p["key"] == key and len(row["same_edges"]) == p["same_edges"]
             and [s["key"] for s in row["spots"]] == keys)
    _require(set(pack) == {"key", "axis_m", "disc_m", "full"}
             and all(type(a) is np.ndarray for a in pack.values()))
    z, mask = pack["disc_m"], pack["full"]
    _require(pack["key"].dtype.kind == "U" and pack["key"].tolist() == keys
             and pack["axis_m"].tolist() == list(AXIS)
             and z.dtype == np.float64 and z.shape == (len(keys), 6, 17, 17)
             and mask.dtype == np.bool_ and mask.shape == (len(keys), 17, 17)
             and row["files"]["pressure.npz"]["arrays"] == {k: _identity(a) for k, a in pack.items()})
    _require(np.where(mask[:, None], np.isfinite(z), np.isnan(z)).all())
    for i, s in enumerate(row["spots"]):
        _spot(s, z[i], mask[i])
    return p


def _prepare(rows, packs, reference):
    _require(len(rows) == len(packs) == 219 and len(reference) == 1266)
    _require(all(v is None or _number(v) for v in reference.values()))
    groups = defaultdict(list)
    frozen, keys = [], set()
    job = rows[0]["binding"]["job_sha256"]
    for i, row in enumerate(rows, 1):
        key = f"{i:03d}"
        pack = packs[key]
        p = _station(row, pack, key, job)
        by_key = {s["key"]: (s, z) for s, z in zip(row["spots"], pack["disc_m"], strict=True)}
        keys.update(by_key)
        edges = sorted([e["key_a"], e["key_b"], e["bin15"], e["inv_weight"]]
                       for e in row["same_edges"])
        frozen.append([key, p["site"], p["orbit"], p["frames"], p["point_keys"], edges])
        for ka, kb, _, inv in edges:
            a, za = by_key[ka]
            b, zb = by_key[kb]
            ra, rb = reference[ka], reference[kb]
            ref = None if ra is None or rb is None else float(rb) - float(ra)
            frame = int(ka.split("/")[1])
            _require(frame == a["record"] == b["record"] and type(inv) is int and inv > 0)
            groups[p["orbit"]].append(_Edge(Fraction(1, inv), frame, a, b, za, zb, ref))
    _require(keys == set(reference) and len(groups) == 8
             and hashlib.sha256(json.dumps(frozen, separators=(",", ":")).encode()).hexdigest()
             == GEOMETRY)
    _require(all(sum(e.weight for e in edges) == Fraction(1, 8) for edges in groups.values()))
    return groups


def _cell(z, shift, radius):
    """Stay in the certified square even on the last row/column (0*NaN is NaN)."""
    start, stop = WINDOWS[radius]
    u, v = 8. + shift / .75
    j, i = (max(start, min(stop-2, math.floor(t))) for t in (u, v))
    x, y = u-j, v-i
    nw, se = z[PAIR, i, j], z[PAIR, i+1, j+1]
    if x >= y:
        return (1-x)*nw + (x-y)*z[PAIR, i, j+1] + y*se
    return (1-y)*nw + (y-x)*z[PAIR, i+1, j] + x*se


def _loss(e, shift, radius):
    if shift is None:  # Official nominal D5 is independently integrated.
        a, b = (np.array(s["common"]["disc_m"])[PAIR] for s in (e.a, e.b))
    else:
        a, b = _cell(e.za, shift, radius), _cell(e.zb, shift, radius)
    inv, gs = abs(b-a-e.ref)
    return float(e.weight) * float(inv-gs)


def _solve(orbit, edges, radius):
    u, v = WINDOWS[radius]
    mass = sum(e.weight for e in edges)
    w = np.array([float(e.weight/mass) for e in edges])
    pred = np.stack([e.zb[PAIR, u:v, u:v] - e.za[PAIR, u:v, u:v] for e in edges])

    def margin(field):
        return np.array([[sum(s["pressure"][str(radius)][field][k] for s in (e.a, e.b))
                          for k in PAIR] for e in edges])

    ip, fp = margin("interpolation_m"), margin("numerical_m")
    t = ShiftTable(AXIS[u:v], pred, [e.ref for e in edges], w,
                   [orbit]*len(edges), [e.frame for e in edges],
                   radius_m=radius, error_m=ip+fp)
    o = t.compare(0, 1, mode="track", tolerance_m=TOL, max_splits=BUDGET)
    if not o["ok"] or len(o["groups"]) != 1 or not t.audit(o):
        raise ArithmeticError("failed SP01 partition or witness audit")
    m = float(mass)
    shifts = o["shifts_es_m"][:, 0]
    if not ((o["shifts_es_m"] == shifts[:, None]).all()
            and (np.hypot(*shifts.T) <= radius+1e-12).all()):
        raise ArithmeticError("infeasible shared witness")
    witness = o["witness_m"]*m
    replay = [math.fsum(_loss(e, d, radius) for e in edges) for d in shifts]
    discrepancy = float(np.max(abs(witness-replay)))
    if not math.isfinite(discrepancy) or discrepancy > 1e-9*m:
        raise ArithmeticError("endpoint replay failed")
    g = o["groups"][0]
    # Round the diagnostic cap up to avoid exporting an exact extreme residual.
    pad = 2e-10 * (1. + float(abs(t.residual).max())) * m
    record = dict(
        table_outer_m=(o["outer_m"]*m).tolist(),
        table_witness_m=witness.tolist(),
        table_gap_m=(o["gap_m"]*m).tolist(),
        table_zero_m=math.fsum(_loss(e, np.zeros(2), radius) for e in edges),
        nominal_m=math.fsum(_loss(e, None, radius) for e in edges),
        source_error_m=o["source_error_m"]*m,
        source_outer_m=(o["source_outer_m"]*m).tolist(),
        source_inner_endpoints_m=(o["source_inner_endpoints_m"]*m).tolist(),
        source_gap_m=(o["source_gap_m"]*m).tolist(),
        interpolation_m=float(w @ ip.sum(axis=1))*m,
        numerical_m=float(w @ fp.sum(axis=1))*m,
        final_pad_cap_m=math.ldexp(1., math.frexp(pad)[1]),
        replay_discrepancy_cap_m=discrepancy,
        splits=int(o["splits"]), converged=bool(o["converged"]),
        stop=g["stop"], shifts_es_m=shifts.tolist())
    if not math.isclose(record["source_error_m"], record["interpolation_m"]+record["numerical_m"],
                        rel_tol=1e-12, abs_tol=1e-15):
        raise ArithmeticError("inconsistent source allowance")
    return record


def _add(records):
    """Product of track disks. Both endpoint shifts are in the track records."""
    total = {}
    for k in ("table_outer_m", "table_witness_m", "table_gap_m", "source_outer_m",
              "source_inner_endpoints_m", "source_gap_m"):
        total[k] = [math.fsum(r[k][i] for r in records) for i in (0, 1)]
    for k in ("nominal_m", "table_zero_m", "source_error_m", "interpolation_m", "numerical_m",
              "final_pad_cap_m", "replay_discrepancy_cap_m"):
        total[k] = math.fsum(r[k] for r in records)
    total.update(splits=sum(r["splits"] for r in records),
                 converged=all(r["converged"] for r in records))
    return total


def _report(counts, mass, result):
    full = counts["available"] == sum(counts.values())
    status = "complete" if full else "partial_only" if result else "empty"
    return dict(status=status, edges=sum(counts.values()), counts=counts,
                weight={k: float(v) for k, v in mass.items()},
                weight_exact={k: str(v) for k, v in mass.items()},
                full=result if full else None, partial=None if full else result)


def _radius(groups, radius):
    tracks, records = {}, []
    total = dict.fromkeys(("available", "box_only", "reference_only", "both_missing"), 0)
    mass = dict.fromkeys(total, Fraction())
    for orbit in sorted(groups):
        counts = dict.fromkeys(total, 0)
        weights = dict.fromkeys(total, Fraction())
        available = []
        for e in groups[orbit]:
            box = all(s["pressure"][str(radius)]["box_full"] for s in (e.a, e.b))
            if box and e.ref is not None:
                available.append(e)
                reason = "available"
            elif box:
                reason = "reference_only"
            else:
                reason = "both_missing" if e.ref is None else "box_only"
            counts[reason] += 1
            weights[reason] += e.weight
        for reason in counts:
            total[reason] += counts[reason]
            mass[reason] += weights[reason]
        record = _solve(orbit, available, radius) if available else None
        if record is not None:
            records.append(record)
        tracks[str(orbit)] = _report(counts, weights, record)
    return dict(aggregate=_report(total, mass, _add(records) if records else None), tracks=tracks)


def analyze(rows, packs, reference):
    """Return strict JSON-ready original-weight contributions, inverse minus gs in m.

    rows is the second item returned by contract.read_seal. packs maps station
    numbers to the four NPZ arrays. reference has every beam key, using None
    for missing values. Caller checks seal/job and raw NPZ file digests.
    """
    try:
        groups = _prepare(rows, packs, reference)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError):
        raise ValueError("invalid SP01 inputs") from None
    try:
        out = dict(schema="E008.SP01.1", comparison="inverse-gs", support="same/common/D5/box_full",
                   geometry_sha256=GEOMETRY, mode="track", domain="disk_es_m",
                   max_splits_per_track_radius=BUDGET, tolerance_normalized_m=TOL,
                   radii={str(r): _radius(groups, r) for r in WINDOWS})
        json.dumps(out, allow_nan=False)
    except (AssertionError, ArithmeticError, ValueError):
        # A failed numerical audit must never echo array values.
        raise ArithmeticError("SP01 numerical or partition check failed") from None
    return out
