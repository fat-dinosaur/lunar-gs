"""Cross-check raw NAC geometry without reading any image data."""
import argparse
import math
from pathlib import Path

from runtime import (CENTER, FRAME, PIDS, PLAN, PROBE, R, check, esu, jacobian, local,
                     lonlat, np, pair, project, world)
from tracks import publish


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
    return dict(product_id=c.pid, period_us=c.period*1e6, preroll_et=c.preroll,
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
            head = sp.ckgp(-85600, ticks, 0., "LRO_SC_BUS")[0]
            rotation = sp.pxform("J2000", FRAME, et) @ bus.T @ head.T
            matrix.append(float(np.max(np.abs(rotation-c.pose(line)[1]))))
            for sample in (40., 2531.5, 5039.):
                y = (sample+1.-2548.)*.007
                d = np.array([0., y/(1.+1.81e-5*y*y), 699.62])
                pt = sp.sincpt("ELLIPSOID", "MOON", et, FRAME, "NONE", "-85", c.frame, d)[0]*1000
                surface.append(math.dist(pt, c.ray(sample, line).intercept(R)))
                reprojection.append(math.dist(c.project(pt), (sample, line)))
    return dict(attitude_max_element_diff=max(matrix), max_sincpt_m=max(surface),
                max_roundtrip_px=max(reprojection), n_intercepts=len(surface))


def samples():
    yield "catalogue", CENTER
    yield "overlap", PROBE
    for r in PLAN["fixed_halfwidths_m"]:
        for e in (-r, r):
            for s in (-r, r):
                ll = lonlat(e, -s, PROBE)
                check(np.linalg.norm(world(*ll)-local(e, -s, origin=PROBE)) < 1e-9, "projection")
                yield f"E{e:+d}S{s:+d}", ll


def synthetic(cams):
    out = []
    pb = cams.model
    for name, (lon, lat) in samples():
        for h in PLAN["probe_heights_m"]:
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
                    dz = jacobian(c, target, PLAN["delta_m"])[:, 2]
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
    modes = (("grail", "pds3"), ("regular", "pds3"), ("grail", "xml"))
    for solution, timing in modes:
        name = solution+"_"+timing
        with pair(shared, solution, timing) as cams:
            detail = {pid: camera_details(cams, c) for pid, c in cams.items()}
            checks = independent_checks(cams)
            rows = synthetic(cams)
            errors = [r["closure_m"] for r in rows if "closure_m" in r]
            checks["max_synthetic_closure_m"] = max(errors)
            checks["n_double_view"] = len(errors)
            for k, limit in PLAN["conditions"].items():
                if k != "require_gap_free":
                    check(checks[k] <= limit, f"{name} {k} failed")
            result[name] = dict(checks=checks, cameras=detail)
            if name == "grail_pds3":
                reference = rows
                publish("geometry_samples.csv", rows, verify)
            else:
                result[name]["versus_grail_pds3"] = compare(cams, reference, rows)
            print(name, result[name]["checks"], result[name].get("versus_grail_pds3", ""))
    publish("geometry.json", result, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    main(args.shared, args.verify)
