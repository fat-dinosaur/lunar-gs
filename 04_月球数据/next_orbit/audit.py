"""Fixed synthetic probes, alternative controls and independent numerical checks."""
import argparse
import csv
import io
import json
import math

import numpy as np
from threadpoolctl import threadpool_info

from gate import locked
from reference import PLAN, PIDS, FRAME, R, check, definitions
from runtime import pair, esu, jacobian, local, lonlat, project, world

MODES = (("grail", "v02", "pds3"), ("regular", "v02", "pds3"),
         ("grail", "v01", "pds3"), ("grail", "v02", "xml"))


def hermite(orbit, et):
    """Independent SPK position via squared cardinal polynomials (km)."""
    k = orbit.order
    i = max(0, min(len(orbit.t)-k, int(orbit.t.searchsorted(et))-k//2))
    t = orbit.t[i:i+k]
    out = np.zeros(3)
    for j, u in enumerate(t):
        sel = np.delete(t, j)
        w = np.prod((et-sel)/(u-sel))
        v = np.sum(1./(u-sel))
        p, d = orbit.x[i+j].reshape(2, 3)
        out += w*w*((1.-2.*(et-u)*v)*p+(et-u)*d)
    return out


def direct_checks(cams):
    sp = cams.model.sp
    matrix, state, surface, reprojection = [], [], [], []
    for c in cams.values():
        for l in (0., 12500.125, 26111.5, 39765.25, c.nl-1):
            et = c.et(l)
            rotation = sp.rotation(et, independent=True)
            position, pose = c.pose(l)
            center = 1000*(sp.me(et)@hermite(sp.at(et)[-85], et))
            state.append(math.dist(center, position))
            matrix.append(float(np.max(np.abs(rotation-pose))))
            for u in (24., 2531.5, 5023.):
                y = (u+1.-2496.)*(-.007)
                d = rotation@np.array([0., y/(1.+1.83e-5*y*y), 701.57])
                d = d/np.linalg.norm(d)
                foot = center-(center@d)*d
                hit = foot-math.sqrt(R**2-foot@foot)*d
                surface.append(math.dist(hit, c.ray(u, l).intercept(R)))
                reprojection.append(math.dist(c.project(hit), (u, l)))
    return dict(max_attitude_diff=max(matrix), max_hermite_position_m=max(state),
                max_sincpt_m=None, max_direct_sphere_m=max(surface),
                max_roundtrip_px=max(reprojection), n_intercepts=len(surface),
                max_fk_example_m=sp.check_fk())


def poses(cams):
    return {pid: [cam.pose(l) for l in np.linspace(0., cam.nl-1, 51)] for pid, cam in cams.items()}


def pose_diff(src, dst):
    diff = {}
    for pid in PIDS:
        m, arc = [], []
        for (p, a), (q, b) in zip(src[pid], dst[pid], strict=True):
            m.append(math.dist(p, q))
            rot = a.T@b
            sine = np.linalg.norm(rot-rot.T)/(2*math.sqrt(2))
            arc.append(3600*math.degrees(math.atan2(sine, .5*(np.trace(rot)-1.))))
        diff[pid] = dict(max_translation_m=max(m), max_rotation_arcsec=max(arc))
    return diff


def check_engine(cams, ref, records):
    """A CSPICE run must also agree with the portable reader at fixed epochs."""
    with pair(solution=cams.solution, bus=cams.bus, timing=cams.timing, engine="direct") as direct:
        reference = ref.synthetic(direct)
        diffs = pose_diff(poses(cams), poses(direct))
        control = ref.compare(cams, reference, records)
        check(control["support_changes"] == 0 and control["max_shift_px"] <= PLAN["checks"]["max_roundtrip_px"],
              "different support or pixels from direct reader")
        for row in diffs.values():
            check(row["max_translation_m"] <= PLAN["checks"]["max_sincpt_m"]
                  and math.radians(row["max_rotation_arcsec"]/3600.) <= PLAN["checks"]["max_attitude_diff"],
                  "different pose from direct reader")
        return dict(poses=diffs, probes=control)


def main(engine, verify):
    stations, _ = locked()
    probe = tuple(float(stations[0][k]) for k in ("lon_e_deg", "lat_n_deg"))
    ref = definitions("audit", "publish camera_details independent_checks samples synthetic compare",
                      PROBE=probe, io=io, world=world, esu=esu, jacobian=jacobian,
                      local=local, lonlat=lonlat, project=project)
    audit = dict(engine=engine, frame=FRAME, radius_m=R, first_committed=stations[0]["site"],
                 cspice_sincpt_run=engine == "cspice", modes={})
    records = []
    for solution, bus, timing in MODES:
        name = "_".join((solution, bus, timing))
        with pair(solution=solution, bus=bus, timing=timing, engine=engine) as cams:
            detail = {pid: ref.camera_details(cams, c) for pid, c in cams.items()}
            tests = direct_checks(cams) if engine == "direct" else ref.independent_checks(cams)
            rows = ref.synthetic(cams)
            closures = [r["closure_m"] for r in rows if "closure_m" in r]
            check(len(rows) == 110 and closures, "empty synthetic stereo")
            tests.update(max_synthetic_closure_m=max(closures), n_double_view=len(closures),
                         max_utc_edge_ms=max(abs(d) for c in detail.values() for d in c["edges_minus_utc_tags_ms"]),
                         max_sclk_edge_ms=max(abs(d) for c in detail.values() for d in c["edges_minus_sclk_tags_ms"]))
            for k, limit in PLAN["checks"].items():
                if k == "max_interpolation_px":
                    # The all-station Lines vs exact test belongs to sites.py.
                    continue
                if k == "continuous_coverage":
                    check(all(set(d) == {"-85", "-85000", "-85610"} for d in cams.coverage.values()), "coverage")
                elif k == "max_sincpt_m" and engine == "direct":
                    check(tests["max_direct_sphere_m"] <= limit and tests["max_hermite_position_m"] <= limit,
                          name+" direct check")
                else:
                    check(tests[k] <= limit, name+" "+k+" failed")
            result = audit["modes"][name] = dict(checks=tests, cameras=detail)
            if engine == "cspice":
                result["versus_direct"] = check_engine(cams, ref, rows)
            if not records:
                first, baseline = rows, poses(cams)
            else:
                result["versus_main"] = ref.compare(cams, first, rows)
                result["pose_change"] = pose_diff(baseline, poses(cams))
            records.extend(dict(mode=name, **row) for row in rows)
            print(name, tests, result.get("versus_main", {}), flush=True)
    prefix = "" if engine == "direct" else engine+"_"
    ref.publish(prefix+"geometry.json", audit, verify)
    ref.publish(prefix+"geometry_samples.csv", records, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("direct", "cspice"), default="direct")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(all(x["num_threads"] == 1 for x in threadpool_info()), "CPU single thread required")
    main(args.engine, args.verify)
