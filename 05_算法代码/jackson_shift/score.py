"""Original-weight common-domain diagnostic. This module never scores the common6 primary."""
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .bounds import CAP, PAIRS, LEFT, RIGHT, combined, envelope, geometry, loss, node_extrema
from .inputs import METHODS, MID, ORBITS, RADII, prepare, pressure_root, require, track

LABELS = ("all", "reference", "common6", "common", "lost_6_to_10", "nominal",
          "circle", "circle_reference", "box", "core", "lost_nominal_to_core",
          "missing_reference", "uncertified_service")


def _support(t, circle, box):
    a, b = t.a, t.b
    ref = np.isfinite(t.y)
    six = t.six[a] & t.six[b]
    ten = t.valid[a, MID] & t.valid[b, MID]
    circle, box = circle[a] & circle[b], box[a] & box[b]
    core, nominal = box & ref, ten & ref
    masks = (np.ones(len(a), bool), ref, six, ten, six & ~ten, nominal,
             circle, circle & ref, box, core, nominal & ~core, ~ref, ref & ~box & ~t.blank)
    den = [Fraction(1, k) for k in t.den]
    mass = [sum((w for w, use in zip(den, mask, strict=True) if use), Fraction()) for mask in masks]
    return core, mass, np.array([int(mask.sum()) for mask in masks])


def _one_track(t, radius):
    g = geometry(radius)
    circle, box, interp, fp = t.pressure[radius]
    core, mass, counts = _support(t, circle, box)
    a, b, w = t.a, t.b, t.w
    ok = t.valid[a] & t.valid[b] & np.isfinite(t.y)[:, None]
    # Missing endpoints stay NaN. Apply the common service cost explicitly, never fill heights.
    raw = t.z[b]-t.z[a]-t.y[:, None, None]
    center = t.center[b]-t.center[a]-t.y[:, None]
    z = raw[:, :, g.nodes]
    z[:, :, 0] = center
    active = ok[:, g.nodes]
    require(np.array_equal(np.isfinite(z).all(axis=1), active), "node availability")
    cost = np.where(active[:, None, :], loss(z), CAP)
    risks = np.einsum("e,emk->km", w, cost)
    eligible = np.einsum("e,emk->km", w*core, cost)
    gains = risks[:, LEFT]-risks[:, RIGHT]
    core_gains = eligible[:, LEFT]-eligible[:, RIGHT]
    full_w = w @ active
    lost = w @ (active[:, :1] & ~active)
    recovered = w @ (~active[:, :1] & active)
    # Local errors at the two spots ADD. Include the receipt/table zero discrepancy.
    aa, bb = a[core], b[core]
    correction = abs(t.z[:, :, MID]-t.center)
    numeric = fp[aa]+fp[bb]+correction[aa]+correction[bb]
    ip = interp[aa]+interp[bb]
    eta = numeric+ip
    pieces = envelope(g, raw[core], w[core], eta)
    allowance = lambda x: w[core] @ (x[:, LEFT]+x[:, RIGHT])
    # Engineering roundoff allowance, in original-weight metres.
    scale = max(float(np.max(np.abs(t.z), initial=0., where=np.isfinite(t.z))),
                float(abs(t.y[np.isfinite(t.y)]).max(initial=0.)))
    pad = 1.e-10*(1.+scale)*float(mass[0])
    return SimpleNamespace(mass=mass, counts=counts, pieces=pieces, numeric=allowance(numeric),
                           interpolation=allowance(ip), gains=gains, envelope_nodes=core_gains,
                           risks=risks[0], valid_w=full_w, lost=lost, recovered=recovered, pad=pad)


def _outer(ends, allowance, cap):
    result = np.array([ends[0]-allowance, ends[1]+allowance])
    return np.clip(result, -cap, cap)


def _flips(center, low, high, pad):
    return (((center > pad) & (low < -pad)) | ((center < -pad) & (high > pad))).tolist()


def _aggregate(items, radius):
    g = geometry(radius)
    by_track = [r.mass for r in items]
    mass = dict(zip(LABELS, map(sum, zip(*by_track, strict=True)), strict=True))
    counts = sum(r.counts for r in items)
    gains = np.stack([r.gains for r in items])
    core = np.stack([r.envelope_nodes for r in items])
    nominal, zero_core = gains[:, 0].sum(axis=0), core[:, 0].sum(axis=0)
    vw = np.stack([r.valid_w for r in items])
    lost, recovered = (np.stack([getattr(r, k) for r in items]) for k in ("lost", "recovered"))
    require(abs(vw-vw[:, :1]+lost-recovered).max() < 1.e-12, "coverage accounting")
    cw = np.array([float(r.mass[LABELS.index("core")]) for r in items])
    eta, ip = sum(r.numeric for r in items), sum(r.interpolation for r in items)
    pad = sum(r.pad for r in items)
    central, missing = float(mass["core"]), float(mass["uncertified_service"])
    risk = sum(r.risks for r in items)
    require(abs(vw[:, 0].sum()-float(mass["nominal"])) < 1.e-12
            and np.max(abs(risk[LEFT]-risk[RIGHT]-nominal)) < 1.e-12, "nominal aggregation")
    result = dict(node_count=len(g.nodes), support_counts=counts.tolist(),
                  weights=[float(v) for v in mass.values()], weight_exact=[str(v) for v in mass.values()],
                  track_weights=[[float(v) for v in row] for row in by_track],
                  nominal_core_m=zero_core.tolist(), nominal_excluded_m=(nominal-zero_core).tolist(),
                  interpolation_m=ip.tolist(), numerical_m=eta.tolist(), roundoff_m=pad)
    pieces = [r.pieces for r in items]
    independent_tracks = combined(g, pieces, False)
    for single, label in ((False, "orbit_disk"), (True, "single_disk")):
        outer = independent_tracks
        if single:
            # A single vector is feasible in the product of the track disks, too.
            joint = combined(g, pieces, True)
            outer = np.stack((np.maximum(joint[0], outer[0]), np.minimum(joint[1], outer[1])))
        certified = _outer(outer, pad, CAP*central)
        service = _outer(certified, CAP*missing+pad, CAP*(central+missing))
        latent = _outer(certified, CAP*(1-central)+pad, CAP)
        witness = node_extrema(g.nodes, gains, vw, single)
        restricted = node_extrema(g.nodes, core, np.broadcast_to(cw[:, None], vw.shape), single)
        low, high = [np.asarray(witness[k]["gain_m"]) for k in ("min", "max")]
        lo, hi = [np.asarray(restricted[k]["gain_m"]) for k in ("min", "max")]
        require((certified[0] <= certified[1]).all() and (service[0] <= low+pad).all()
                and (high <= service[1]+pad).all()
                and (certified[0] <= lo+pad).all() and (hi <= certified[1]+pad).all()
                and (low <= nominal+pad).all() and (nominal <= high+pad).all(), "witness outside envelope")
        weight_interval = ([float(vw.sum(axis=0).min()), float(vw.sum(axis=0).max())] if single else
                           [float(vw.min(axis=1).sum()), float(vw.max(axis=1).sum())])
        lost_max, recovered_max = [float(v.sum(axis=0).max() if single else v.max(axis=1).sum())
                                   for v in (lost, recovered)]
        # At the two certified-core witnesses no interpolation allowance is needed.
        # Unknown non-box service can still oppose either endpoint.
        uncertain = CAP*missing+eta+pad
        result[label] = dict(core_outer_m=certified.tolist(), service_outer_m=service.tolist(),
                             latent_outer_m=latent.tolist(), service_weight_range_nodes=weight_interval,
                             max_lost_weight_nodes=lost_max, max_recovered_weight_nodes=recovered_max,
                             service_nodes=witness, core_nodes=restricted,
                             service_node_reversal=_flips(nominal, low, high, pad),
                             core_node_reversal=_flips(zero_core, lo, hi, pad),
                             service_reversal_via_core=_flips(nominal, lo+uncertain, hi-uncertain, pad),
                             service_extremum_gaps_m=np.maximum(0., np.stack(
                                 (lo+uncertain-service[0], service[1]-hi+uncertain))).tolist())
    base = dict(risk_m=risk.tolist(), gain_m=nominal.tolist(), coverage=float(mass["nominal"]),
                latent_outer_m=_outer([nominal, nominal], CAP*float(1-mass["nominal"])+pad, CAP).tolist())
    return base, result


def shift_summary(package: Path, rows: list[dict], refs: dict[str, int | None]) -> dict:
    """Return seven frozen common-D5 pressure contrasts, no rescaling or writing.

    package is the prediction root, its out directory, or a standalone pressure root.
    rows is the second return value of jackson_image.contract.read_seal. Caller owns
    the outer delivery/geometry checks. refs includes every local_id, mm or None.
    """
    groups = prepare(rows, refs)
    root = pressure_root(package)
    results = {k: [] for k in RADII}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for orbit in ORBITS:
            t = track(root, groups[orbit], refs)
            for radius in RADII:
                results[radius].append(_one_track(t, radius))
    out = dict(schema="E014.jackson_shift.1", mask="common", diameter_m=5, cap_m=5,
               orbits=list(ORBITS), methods=list(METHODS), weight_fields=list(LABELS),
               contrasts=[[METHODS[a], METHODS[b]] for a, b in PAIRS],
               node_index="17*row_south+column_east, metres=0.75*(index_on_axis-8)", radii={})
    for r, items in results.items():
        baseline, out["radii"][str(r)] = _aggregate(items, r)
        if "nominal" in out:
            require(out["nominal"] == baseline, "zero node changed between radii")
        out["nominal"] = baseline
    n = len((json.dumps(out, indent=2, allow_nan=False, sort_keys=True)+"\n").encode())
    require(n < 90_000, "oversized pressure report")
    return out
