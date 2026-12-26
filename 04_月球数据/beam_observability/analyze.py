"""Rebuild frozen geometry diagnostics, without reading observations or images."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info

from counterexample import null_demo
from geometry import load_layout, BLOBS, COMMIT
from transfer import (ANGLES, DETAIL, DIAMETERS, WAVELENGTHS, TAU, ZERO, Design,
                      angular_bands, bounded_drift, disk, disk_bands, free_phases,
                      phase, project, waves, wavevectors)
from chart import chart

HERE = Path(__file__).resolve().parent
PLAN = "1b27349a90faf7da25a4f5c44d1d1f56830f1a04bb85e757f8a6670e4467534d"
MAIN = ("all", "3-4", "others")


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def geometry_stats(name, d):
    g = d.g
    delta = g.b-g.a
    length = np.linalg.norm(delta, axis=1)
    axis = np.arctan2(*delta.T)
    axial = g.w@np.exp(2j*axis)
    raw = d.sw*delta
    after = project(raw, d.q)
    s = np.linalg.svd(raw, compute_uv=False)
    t = np.linalg.svd(after, compute_uv=False)
    rank = g.incidence_rank()
    return dict(group=name, edges=len(g.a), original_mass=g.weights.sum(),
                sites=len(set(g.sites)), frames=len(set(g.frames)), endpoints=len(set(g.keys.ravel())),
                incidence_rank=rank, channel_rank=d.q.shape[1], projected_rank=rank-d.q.shape[1],
                axis_deg=(np.degrees(np.angle(axial))*.5)%180., axial_concentration=abs(axial),
                length_min_m=length.min(), length_mean_m=g.w@length, length_max_m=length.max(),
                slope_raw_hi_m=s[0], slope_raw_lo_m=s[1], slope_proj_hi_m=t[0], slope_proj_lo_m=t[1])


def point_scan(d):
    rows = []
    for wl in WAVELENGTHS:
        row = d.gains(wavevectors(wl, ANGLES))
        if ((row["lo"] > row["hi"]+1.e-8).any()
                or (row["hi"] > row["raw_hi"]+1.e-8).any()
                or (row["raw_hi"] > row["cap"]+1.e-8).any()):
            raise ArithmeticError("phase bounds")
        rows.append(row)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def scan_rows(name, results, diameter):
    scale = abs(disk(WAVELENGTHS, diameter))[:, None]
    lo, hi, rms = (scale*results[k] for k in ("lo", "hi", "rms"))
    summary = dict(group=name, diameter_m=diameter, directions=len(ANGLES),
                   wavelengths=len(WAVELENGTHS), numerical_floor_zero=int((lo <= ZERO).sum()),
                   weak_every_phase=int((hi <= TAU).sum()), weak_some_phase=int((lo <= TAU).sum()))
    rows = []
    for i, wl in enumerate(WAVELENGTHS):
        if wl not in DETAIL and (name not in MAIN or diameter != 6.):
            continue
        j = int(lo[i].argmin())
        rows.append(dict(group=name, wavelength_m=wl, diameter_m=diameter,
                         signed_kernel=float(disk(wl, diameter)), floor_min=lo[i, j],
                         floor_min_angle_deg=ANGLES[j], minimizing_phase_deg=np.degrees(results["phase_rad"][i, j]),
                         floor_max=lo[i].max(), ceiling_min=hi[i].min(), ceiling_max=hi[i].max(),
                         phase_rms_min=rms[i].min(), phase_rms_max=rms[i].max(),
                         raw_floor_min=(scale[i]*results["raw_lo"][i]).min(),
                         weak_all_count=int((hi[i] <= TAU).sum()),
                         weak_some_count=int((lo[i] <= TAU).sum()),
                         numeric_floor_zero_count=int((lo[i] <= ZERO).sum())))
    return summary, rows


def sectors(name, g):
    for wl in DETAIL:
        for diameter in DIAMETERS if name in MAIN else (6.,):
            yes, maybe = angular_bands(g, wl, diameter)
            width = sum(b-a for a, b in yes)
            residual = sum(b-a for a, b in maybe)
            if width+residual > 180.+1.e-8:
                raise ArithmeticError("overlapping sectors")
            yield dict(group=name, wavelength_m=wl, diameter_m=diameter, certified_deg=width,
                       unresolved_deg=residual, intervals_deg=" | ".join(f"{a:g}..{b:g}" if
                       a.is_integer() and b.is_integer() else f"{a:.7f}..{b:.7f}" for a,b in yes))


def drift_rows(d):
    tracks, sites = d.groups(d.g.tracks), d.groups(d.g.sites)
    angles = np.arange(0., 180., 5.)
    for wl in DETAIL:
        k = wavevectors(wl, angles)
        z = d.sw*waves(d.g, k, 6.)
        base = phase(project(z, d.q))[0]
        tlo, thi = free_phases(d, z, tracks)
        slo, shi = free_phases(d, z, sites)
        blo, bhi = bounded_drift(d, k, 6.)
        # Use nested feasible sets to share only valid upper witnesses.
        thi = np.minimum(thi, bhi)
        if wl <= 4.:  # 2 m then spans a whole phase period on [-T,T].
            bhi = thi.copy()
        shi = np.minimum(shi, thi)
        for a,b in [(blo, bhi), (bhi, base), (tlo, thi), (slo, shi), (slo, thi),
                    (tlo, bhi), (slo, tlo)]:
            if (a > b+1.e-8).any():
                raise ArithmeticError("phase relaxation inconsistent")
        for i, angle in enumerate(angles):
            yield dict(wavelength_m=wl, angle_deg=angle, common_min=base[i],
                       track_T2_lo=blo[i], track_T2_hi=bhi[i], free_track_lo=tlo[i],
                       free_track_hi=thi[i], free_site_lo=slo[i], free_site_hi=shi[i])


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return buf.getvalue()


def generate():
    pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
    if not pools or any(n != 1 for _, n in pools):
        raise RuntimeError("use a single CPU thread")
    if digest(HERE/"PLAN.md") != PLAN:
        raise RuntimeError("plan mismatch")
    g = load_layout()
    d = Design(g)
    geometry, scores, intervals, counts = [], [], [], []
    charts = {}
    for name, sub in g.groups():
        local = Design(sub)
        geometry.append(geometry_stats(name, local))
        r = point_scan(local)
        if name in MAIN:
            charts[name] = r
        for size in DIAMETERS:
            item, rows = scan_rows(name, r, size)
            counts.append(item)
            scores.extend(rows)
        intervals.extend(sectors(name, sub))
    summary = dict(commit=COMMIT, blobs=BLOBS, plan_sha256_lf=PLAN, threads=pools,
                   synthetic_seed=834119, threshold=TAU, zero=ZERO, wavelength_count=len(WAVELENGTHS),
                   angle_count=len(ANGLES), bands={}, null_example=null_demo(g))
    for diameter in DIAMETERS[1:]:
        bands, zeros = disk_bands(diameter)
        summary["bands"][str(int(diameter))] = dict(weak_closed_m=bands, disk_zeros_m=zeros)
    files = sorted(HERE.glob("*.py"))
    for directory in ("beam_group", "laser_support"):
        files.extend(p for p in (HERE.parent/directory).glob("*.py")
                     if not p.name.startswith(("test_", "verify")))
    summary["sha256_lf"] = {p.relative_to(HERE.parent).as_posix(): digest(p) for p in files}
    return {"geometry.csv": as_csv(geometry), "scan.csv": as_csv(scores),
            "scan_counts.csv": as_csv(counts), "sectors.csv": as_csv(intervals),
            "drift.csv": as_csv(list(drift_rows(d))),
            "response.svg": chart(charts),
            "audit.json": json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)+"\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    for name, data in generate().items():
        path = HERE/name
        if args.save:
            path.write_text(data, encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != data:
            raise ValueError(f"recomputed {name} differs")
        print(name, len(data.encode("utf-8")), "written" if args.save else "verified")
