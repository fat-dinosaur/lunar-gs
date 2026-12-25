"""Frozen, reproducible synthetic design comparison, without any measurement inputs."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info

from figure import render
from layouts import (BASE, PRIMARY, PREMIUM, SWAP, Design, assemble, catalog, controls,
                     diagnose, directions, load_layout, templates)
from bounds import Probe, certify, exchange, grid_modes, location, powers
from beam_observability import bounded_drift, waves
from beam_observability.geometry import BLOBS, COMMIT

HERE = Path(__file__).resolve().parent
SHA = "6ad5781707c21af5a0cdb994b9a66d87ef5fb3206dea2b0ec078d7131ae264c1"
STRESS = [2., 4., 6., 8., 96., 128.]


def digest(p):
    return sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def ensure(ok, message):
    if not ok:
        raise ArithmeticError(message)


def compare_motion(offers, q):
    g = assemble(offers)
    design = Design(g)
    k = q*2.*np.pi
    values = design.gains(k, 8.)
    lo, hi = bounded_drift(design, k, 8., shift_m=2.)
    independent = np.sqrt(powers([Probe(p) for p in offers], q).mean(axis=1))
    for a, b in ((independent, lo), (lo, hi), (hi, values["lo"]),
                 (values["lo"], values["raw_lo"])):
        ensure((a <= b+1.e-8).all(), "phase relaxation conflict")
    return dict(raw=values["raw_lo"], fixed=values["lo"], t2_lower=np.maximum(0., lo-1.e-10),
                t2_upper=hi+1.e-10, independent=independent)


def evaluate(name, offers, cert=None):
    probes = [Probe(o) for o in offers]
    if cert is None:
        cert = certify(probes)
    q = grid_modes()
    report = compare_motion(offers, np.vstack((q, cert.witness)))
    values = report["independent"]
    ensure(abs(values[-1]-cert.upper) < 1.e-8 and cert.lower <= values.min()+1.e-8, "witness mismatch")
    # Keep the most adverse known feasible point, including the original grid.
    j = values.argmin()
    witness = cert.witness if j == len(q) else q[j]
    wl, angle = location(witness)
    # Independently eliminate channel biases by weighted least squares and
    # then find the worst phase from the two-column singular values.
    check = []
    for offer in offers:
        one = offer.matrix()
        z = waves(one, 2.*np.pi*witness[None], 8.)
        matrix = np.hstack((z.real, -z.imag))*np.sqrt(one.w)[:, None]
        channel = one.incidence()*np.sqrt(one.w)[:, None]
        residual = matrix-channel@np.linalg.lstsq(channel, matrix, rcond=None)[0]
        check.append(np.linalg.svd(residual, compute_uv=False)[-1]**2)
    ensure(abs(np.sqrt(np.mean(check))-values[j]) < 1.e-8, "independent witness SVD")
    n = len(offers)
    footprint_count = sum(p.returns for p in offers)
    geom = assemble(offers)
    ensure(abs(geom.w.sum()-1.) < 1.e-12, "weight drift")
    for p in offers:
        ensure(len(set(p.frame)) == 3 and p.returns == (7 if p.layout == PREMIUM else 6),
               "resource mismatch")
        ensure(np.linalg.norm(np.vstack([p.a, p.b]), axis=1).max()+6. < 96., "support")
    gain = dict(name=name, passes=n, frames=3*n, echoes=footprint_count, edges=len(geom.a),
                layout=" ".join(o.code for o in offers),
                axis_dimension=directions(geom)["effective_dimension"],
                floor=cert.lower, feasible=values[j], gap=values[j]-cert.lower,
                sum_power_lower=n*cert.lower**2, sum_power_upper=n*values[j]**2,
                worst_wavelength_m=wl, worst_angle_deg=angle, splits=cert.splits, stop=cert.stop)
    motion = dict(name=name, **{"grid_"+key: a[:-1].min() for key, a in report.items()},
                  **{"witness_"+key: a[j] for key, a in report.items()})
    stress = []
    freq = grid_modes(STRESS)
    for d in (4., 6., 8.):
        v = np.sqrt(powers(probes, freq, d).mean(axis=1)).reshape(len(STRESS), -1)
        stress.append(dict(name=name, diameter_m=d, **{f"wl_{int(w)}m": a.min() for w,a in zip(STRESS,v)}))
    return gain, motion, stress


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k,v in row.items()})
    return buf.getvalue()


def restricted_limit(g, shapes):
    """A single weak mode even before bias projection, valid for any common phase."""
    choices = [shapes["A"].offer(BASE), *catalog(g, shapes, limited=True)]
    angles = [p.angle_deg for p in choices[1:]]
    mid = .5*(min(angles)+max(angles))
    angle = mid+90.
    q = np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle))])
    layout = assemble(choices)
    span = np.max(abs((layout.b-layout.a)@q))
    bound = float(2.*np.pi*span/64.)+1.e-10
    # Independent exact maximum over phase for each edge before the disk.
    exact = float(np.max(abs(waves(layout, q[None]*2.*np.pi/64.))))
    ensure(exact <= bound, "invalid chord envelope")
    return dict(angle_deg=angle, wavelength_m=64., max_projected_m=float(span),
                edges=len(layout.a), point_max=exact, raw_upper=bound, excludes_005=bound < .05)


def solve_all(g, shapes):
    gains, motion, stress, optima, history = [], [], [], [], []
    selected = {}
    root = shapes["A"].offer(BASE)

    def record(name, seq, cert=None):
        gain, comparison, tests = evaluate(name, seq, cert)
        gains.append(gain)
        motion.append(comparison)
        stress.extend(tests)
        return gain

    record("base", [root])
    for layout in (PRIMARY, PREMIUM):
        for budget in (range(1, 5) if layout == PRIMARY else [3]):
            stem = f"{layout}_{budget}"
            controls_by_name = controls(shapes, budget, layout)
            controls_rows = [record(f"{stem}_{k}", seq) for k,seq in controls_by_name.items()]
            for limited in ([True, False] if layout == PRIMARY else [False]):
                name = f"{stem}_"+("restricted" if limited else "expanded")
                choices = catalog(g, shapes, limited, layout)
                seq, cert, upper, trace, total = exchange(root, choices, budget)
                selected[name] = seq
                gain = record(name, seq, cert)
                if not limited:
                    ensure(all(x["floor"] <= upper+1.e-8 for x in controls_rows),
                           "feasible control beats catalog upper")
                ensure(all(x["echoes"] == gain["echoes"] for x in controls_rows), "unequal budget")
                row = dict(name=name, extra_passes=budget, extra_frames=budget*3,
                           extra_echoes=gain["echoes"]-6, offers=len(choices), plans=total,
                           first_grid_optimum=trace[0]["before"], lower=cert.lower, upper=upper,
                           gap=upper-cert.lower, exchanges=len(trace), target_met=upper-cert.lower <= .005)
                for tau in (.05, .10):
                    row[f"line_{int(tau*100)}"] = ("guaranteed" if cert.lower >= tau else
                                                  "excluded" if upper < tau else "open")
                optima.append(row)
                history.extend(dict(name=name, **item) for item in trace)
                print(name, total, round(cert.lower, 7), round(upper, 7), len(trace), flush=True)
    for variant in (SWAP, PREMIUM):
        src = selected["six_3_expanded"]
        seq = [root]+[shapes[p.name].offer(p.angle_deg, variant) for p in src[1:]]
        record(f"{variant}_3_matched", seq)
    for b in range(1, 5):
        seq = selected[f"six_{b}_expanded"]
        for j in range(len(seq)):
            record(f"six_{b}_drop_{j}", seq[:j]+seq[j+1:])
    # Post-primary cross-checks in CHECK_PLAN.md. No feedback to the search.
    even = controls(shapes, 4)["even"]
    chosen = selected["six_4_expanded"]
    for key, geometry, labels in (("even", even, chosen), ("expanded", chosen, even)):
        seq = [shapes[label.name].offer(p.angle_deg) for p, label in zip(geometry, labels)]
        record(f"cross_{key}_other_shapes", seq)
    return {"plans.csv": as_csv(gains), "motion.csv": as_csv(motion), "stress.csv": as_csv(stress),
            "optima.csv": as_csv(optima), "exchange.csv": as_csv(history)}


def run():
    ensure(digest(HERE/"PLAN.md") == SHA, "frozen plan changed")
    pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
    ensure(pools and all(t == 1 for _,t in pools), "use one CPU thread")
    g = load_layout()
    shapes = templates(g)
    sites = sorted(set(g.sites))
    unique_tracks = [len(set(g.tracks[g.sites == s])) for s in sites]
    profile = dict(geometry_commit=COMMIT, public_blobs=BLOBS, threads=pools, synthetic_seed=836119,
                   sites=len(sites), max_tracks_per_site=max(unique_tracks),
                   sites_with_multiple_tracks=sum(n > 1 for n in unique_tracks),
                   all=directions(g), main_pair=directions(g.take(g.pair == "3-4")),
                   templates={}, hashes_lf={})
    for key, shape in shapes.items():
        geom = shape.offer(BASE, PREMIUM)
        radius = np.linalg.norm(np.vstack([geom.a, geom.b]), axis=1).max()
        profile["templates"][key] = dict(geometry_key=shape.source, eligible=shape.count,
                                         primary_length_m=shape.length, max_radius_m=radius,
                                         clearance_after_guard_m=96.-6.-radius)
    profile["restricted_check"] = restricted_limit(g, shapes)
    tracks = []
    for t in sorted(set(g.tracks)):
        sub = g.take(g.tracks == t)
        for key, r in (("all", sub), ("3-4", sub.take(sub.pair == "3-4"))):
            tracks.append(dict(orbit=t, sample=key, **directions(r)))
    files = list(HERE.glob("*.py"))+[HERE/"PLAN.md", HERE/"IMPLEMENTATION.md", HERE/"CHECK_PLAN.md"]
    files += [HERE.parent/"beam_observability"/s for s in ("geometry.py", "transfer.py", "__init__.py")]
    profile["hashes_lf"] = {p.relative_to(HERE.parent).as_posix(): digest(p) for p in sorted(files)}
    rows = {"audit.json": json.dumps(profile, indent=2, allow_nan=False)+"\n",
            "orbits.csv": as_csv(tracks), "subsets.csv": as_csv(diagnose(g))}
    rows.update(solve_all(g, shapes))
    rows['design.svg'] = render(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    for name, data in run().items():
        path = HERE/name
        if args.save:
            path.write_text(data, encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != data:
            raise ValueError(f"recomputed {name} differs")
        print(name, "saved" if args.save else "verified")
