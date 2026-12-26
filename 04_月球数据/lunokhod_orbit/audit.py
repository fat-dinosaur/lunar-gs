"""Cross-check raw NAC geometry without reading any image data."""
import argparse
import math
from pathlib import Path

import csv
import io
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lunokhod_orbit.runtime import (CACHE, CENTER, FRAME, HERE, PIDS, PLAN, PROBE, R,
                                     check, esu, jacobian, local, lonlat, np, pair, project, world)


def publish(name, data, verify):
    if name.endswith(".csv"):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for r in data for k in r),
                                lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
        text = stream.getvalue()
    else:
        text = json.dumps(data, indent=2, allow_nan=False, sort_keys=True)+"\n"
    if verify:
        check((HERE/name).read_text(encoding="utf8") == text, "different "+name)
    else:
        (CACHE/name).write_text(text, encoding="utf8", newline="\n")


def camera_details(cams, c):
    pb = cams.model
    sp = pb.sp
    meta = pb.SCENES[c.pid]
    tags = ["START", "STOP"]
    declared = np.array([sp.str2et(meta[tag+"_TIME"]) for tag in tags])
    clocks = np.array([sp.scs2e(-85, meta["SPACECRAFT_CLOCK_"+tag+"_COUNT"]) for tag in tags])
    centers = np.array([c.et(0.), c.et(c.nl-1)])
    edges = np.array([c.et(-.5), c.et(c.nl-.5)])
    s, l = (c.ns-1)/2, (c.nl-1)/2
    center = c.ray(s, l).intercept(R)
    lat, lon, _ = pb.geographic(center)
    ds, dl = [(c.ray(u, v).intercept(R)-center) @ esu(center) for u, v in ((s+1, l), (s, l+1))]
    bus_velocity = sp.spkgeo(-85, c.et(l), "J2000", 301)[0][3:]
    bus_v = sp.pxform("J2000", "LRO_SC_BUS", c.et(l)) @ bus_velocity
    obs = c.pose(l)[0]-center
    sun = sp.spkpos("SUN", c.et(l), FRAME, "NONE", "MOON")[0]*1000-center
    angles = [math.degrees(sp.vsep(a, b)) for a, b in ((center, sun), (center, obs), (sun, obs))]
    with (HERE/"index.csv").open(encoding="utf8") as f:
        label = next(r for r in csv.DictReader(f) if r["pid"] == c.pid)
    check(label["frame"] == meta["FRAME_ID"] and label["flight"] == "+X" and bus_v[0] > 0
          and meta["START_TIME"] == label["start"] and meta["STOP_TIME"] == label["stop"]
          and meta["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"] == label["sclk"], "conflicting metadata")
    return dict(product_id=c.pid, period_us=c.period*1e6, preroll_et=c.preroll,
                web_incidence_emission_delta_deg=[a-float(label[k]) for a, k in
                                                   zip(angles, ("incidence", "emission"))],
                web_nominal_gsd_m=float(label["gsd"]),
                mid_pixel_area_m2=float(np.linalg.norm(np.cross(ds, dl))),
                mid_sample_step_m=float(np.linalg.norm(ds)), mid_line_step_m=float(np.linalg.norm(dl)),
                mid_sun_unit_esu=((sun/np.linalg.norm(sun))@esu(center)).tolist(),
                mid_observer_unit_esu=((obs/np.linalg.norm(obs))@esu(center)).tolist(),
                input_duration_ms=float(meta["LINE_EXPOSURE_DURATION"].split()[0]),
                first_last_et_s=centers.tolist(),
                first_last_utc=[sp.et2utc(t, "ISOC", 6) for t in centers],
                centers_minus_utc_tags_ms=((centers-declared)*1000).tolist(),
                edges_minus_utc_tags_ms=((edges-declared)*1000).tolist(),
                centers_minus_sclk_tags_ms=((centers-clocks)*1000).tolist(),
                edges_minus_sclk_tags_ms=((edges-clocks)*1000).tolist(),
                spacecraft_v_unit_bus=(bus_v/np.linalg.norm(bus_v)).tolist(),
                mid_lon_lat=[lon, lat], ds_esu_m=ds.tolist(), dl_esu_m=dl.tolist(),
                mid_incidence_emission_phase_deg=angles, intervals=cams.coverage[c.pid])


def independent_checks(cams):
    sp = cams.model.sp
    check(np.allclose(sp.bodvrd("MOON", "RADII", 3)[1]*1000, R, atol=1e-6, rtol=0),
          "wrong reference sphere")
    matrix, surface, reprojection = [], [], []
    for c in cams.values():
        for line in (0., 12500.125, 26111.5, 39765.25, c.nl-1):
            et = c.et(line)
            ticks = sp.sce2c(-85, et)
            bus = sp.ckgp(-85000, ticks, 0., "J2000")[0]
            head = sp.ckgp(-85610, ticks, 0., "LRO_SC_BUS")[0]
            rotation = sp.pxform("J2000", FRAME, et) @ bus.T @ head.T
            matrix.append(float(np.max(np.abs(rotation-c.pose(line)[1]))))
            for sample in (24., 2531.5, 5023.):
                y = (sample+1.-2496.)*(-.007)
                d = np.array([0., y/(1.+1.83e-5*y*y), 701.57])
                pt = sp.sincpt("ELLIPSOID", "MOON", et, FRAME, "NONE", "-85", c.frame, d)[0]*1000
                surface.append(math.dist(pt, c.ray(sample, line).intercept(R)))
                reprojection.append(math.dist(c.project(pt), (sample, line)))
    return dict(max_attitude_diff=max(matrix), max_sincpt_m=max(surface),
                max_roundtrip_px=max(reprojection), n_intercepts=len(surface))


def samples():
    yield "catalogue", CENTER
    yield "overlap", PROBE
    for r in PLAN["probe_half_m"]:
        for e in (-r, r):
            for s in (-r, r):
                ll = lonlat(e, -s, PROBE)
                check(np.linalg.norm(world(*ll)-local(e, -s, origin=PROBE)) < 1e-9, "projection")
                yield f"E{e:+d}S{s:+d}", ll


def synthetic(cams):
    out = []
    pb = cams.model
    for name, (lon, lat) in samples():
        for h in PLAN["heights_m"]:
            row = dict(probe=name, lon_E=lon, lat_N=lat, height_m=h)
            views = project(cams, lon, lat, h)
            target = world(lon, lat, h)
            rays = []
            for j, pid in enumerate(PIDS, 1):
                c, r = cams[pid], views[pid]
                s, l = r["sample"], r["line"]
                row.update({f"s{j}": s, f"l{j}": l, f"ok{j}": int(r["inside"]),
                            f"reason{j}": r["reason"]})
                if r["inside"]:
                    rays.append(c.ray(s, l))
                    dz = jacobian(c, target, PLAN["sites"]["gradient_step_m"])[:, 2]
                    row.update({f"ds{j}_dh": dz[0], f"dl{j}_dh": dz[1]})
            if len(rays) == 2:
                p, gap, angle = pb.triangulate(*rays)
                row.update(angle_deg=angle, baseline_m=math.dist(*[r.center for r in rays]),
                           closure_m=math.dist(target, p), gap_m=gap)
            out.append(row)
    return out


def compare(cams, ref, test):
    pixel, radial, residual = [], [], []
    changed = 0
    for src, dst in zip(ref, test, strict=True):
        check((src["probe"], src["height_m"]) == (dst["probe"], dst["height_m"]), "sample mismatch")
        changed += int((src["ok1"], src["ok2"]) != (dst["ok1"], dst["ok2"]))
        if "closure_m" not in src or "closure_m" not in dst:
            continue
        rays = []
        for j, c in enumerate(cams.values(), 1):
            u, v = src[f"s{j}"], src[f"l{j}"]
            pixel.append(math.dist((u, v), (dst[f"s{j}"], dst[f"l{j}"])))
            rays.append(c.ray(u, v))
        point, gap, _ = cams.model.triangulate(*rays)
        radial.append(float(np.linalg.norm(point))-R-src["height_m"])
        residual.append(gap)
    return dict(n_both=len(radial), support_changes=changed, max_shift_px=max(pixel),
                radial_error_min_median_max_m=np.percentile(radial, [0, 50, 100]).tolist(),
                max_ray_gap_m=max(residual))


def main(shared, verify):
    result = {}
    modes = (("grail", "v02"), ("regular", "v02"), ("grail", "v01"))
    for solution, bus in modes:
        name = solution+"_"+bus
        with pair(shared, solution, bus=bus) as cams:
            detail = {pid: camera_details(cams, c) for pid, c in cams.items()}
            checks = independent_checks(cams)
            rows = synthetic(cams)
            errors = [r["closure_m"] for r in rows if "closure_m" in r]
            checks["max_synthetic_closure_m"] = max(errors)
            checks["n_double_view"] = len(errors)
            for k, limit in PLAN["checks"].items():
                if k != "continuous_coverage":
                    check(checks[k] <= limit, f"{name} {k} failed")
            result[name] = dict(checks=checks, cameras=detail)
            pose = {pid: [cam.pose(l) for l in np.linspace(0., cam.nl-1, 51)] for pid, cam in cams.items()}
            if name == "grail_v02":
                reference, baseline = rows, pose
                publish("geometry_samples.csv", rows, verify)
            else:
                diff = result[name]["versus_main"] = compare(cams, reference, rows)
                for pid in PIDS:
                    m, arc = [], []
                    for (p, a), (q, b) in zip(baseline[pid], pose[pid]):
                        m.append(math.dist(p, q))
                        rotation = a.T @ b
                        cosine = .5*(np.trace(rotation)-1.)
                        sine = np.linalg.norm(rotation-rotation.T)/(2*math.sqrt(2))
                        arc.append(math.degrees(math.atan2(sine, cosine))*3600)
                    diff[pid] = dict(n_pose=len(arc), max_position_m=max(m),
                                     attitude_min_median_max_arcsec=np.percentile(arc, [0, 50, 100]).tolist())
            print(name, result[name]["checks"], result[name].get("versus_main", ""))
    publish("geometry.json", result, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    main(args.shared, args.verify)
