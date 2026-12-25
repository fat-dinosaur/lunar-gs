"""Independent checks of scan geometry and triangulation. No terrain in the data path."""
from pathlib import Path
import math

import numpy as np

from runtime import DEV, PAIRS, PIDS, R, SEAL, require, valid


def basis(origin):
    up = origin / np.linalg.norm(origin)
    east = np.cross([0., 0., 1.], up)
    east /= np.linalg.norm(east)
    axes = np.column_stack((east, np.cross(east, up), up))
    require(np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-13)
            and abs(np.linalg.det(axes)+1) < 1e-13, "ESU basis")
    return axes


def stats(v):
    x = np.asarray(v, dtype=float)
    require(np.isfinite(x).all() and x.size > 0, "bad diagnostic")
    return dict(zip(("p05", "median", "p95", "max"), np.percentile(x, (5, 50, 95, 100)).tolist()))


def intervals(sp, cams):
    out = {p: {} for p in cams}
    for kind in ("CK", "SPK"):
        for i in range(sp.ktotal(kind)):
            path = sp.kdata(i, kind)[0]
            for obj in (sp.ckobj(path) if kind == "CK" else sp.spkobj(path)):
                if obj not in (-85, -85000, cams[PIDS[0]].id):
                    continue
                win = (sp.ckcov(path, obj, False, "INTERVAL", 0, "TDB")
                       if kind == "CK" else sp.spkcov(path, obj))
                for pid, cam in cams.items():
                    a, b = cam.et(-.5), cam.et(cam.nl-.5)
                    if sp.wnincd(a, b, win):
                        require(str(obj) not in out[pid], "ambiguous kernel")
                        u, v = next((u, v) for u, v in zip(list(win)[::2], list(win)[1::2])
                                    if u <= a <= b <= v)
                        out[pid][str(obj)] = dict(file=Path(path).name, margin_s=min(a-u, v-b))
    for pid, cam in cams.items():
        require(set(out[pid]) == {"-85", "-85000", str(cam.id)}, pid+" kernel gap")
    return out


def check_geometry(pb, cams, table):
    sp = pb.sp
    bounds = intervals(sp, cams)
    result = {}
    for pid, c in cams.items():
        row, meta = table[pid], pb.SCENES[pid]
        start, stop = c.et(0), c.et(c.nl-1)
        errors = [(start-sp.str2et(meta["START_TIME"]))*1000, (stop-sp.str2et(meta["STOP_TIME"]))*1000]
        require(max(map(abs, errors)) <= .6 and start < stop, (pid, errors))
        s, l = (c.ns-1)/2, (c.nl-1)/2
        x, y = c.pose(l)
        require(np.allclose(y.T@y, np.eye(3), atol=1e-10, rtol=0)
                and abs(np.linalg.det(y)-1) < 1e-10, pid+" rotation")
        def ground(u, v):
            ray = c.ray(u, v)
            require(abs(np.linalg.norm(ray.direction)-1) < 1e-11 and
                    ray.direction @ ray.center < 0, "ray direction")
            return ray.intercept(R)
        center = ground(s, l)
        lat, lon, _ = pb.geographic(center)
        ds, dl = ((ground(s+1, l)-center) @ basis(center), (ground(s, l+1)-center) @ basis(center))
        require(ds[0] < 0 and dl[1] * (-1 if row["flight_direction"] == "-X" else 1) > 0, pid)
        diff = [lat-float(row["center_latitude_deg"]), lon-float(row["center_longitude_deg"])]
        require(max(map(abs, diff)) < .05, (pid, diff))
        sun = sp.spkpos("SUN", c.et(l), pb.FRAME, "NONE", "MOON")[0]*1000-center
        angles = [math.degrees(sp.vsep(i, j)) for i, j in
                  ((center, sun), (center, x-center), (sun, x-center))]
        err_ang = [a-float(row[k+"_angle_deg"]) for a, k in zip(angles, ("incidence", "emission", "phase"))]
        require(max(map(abs, err_ang)) < 2, (pid, err_ang))
        # Spanning scientific columns and full product, including both strip ends.
        test_lines = [0, int(row["first_line"]), l, int(row["stop_line"])-1, c.nl-1]
        rt = [math.dist(c.project(ground(i, j)), (i, j))
              for i in (c.span[0], s, c.span[1]-1) for j in test_lines]
        require(max(rt) < .002, pid+" pixel closure")
        result[pid] = dict(intervals=bounds[pid], period_us=c.period*1e6, preroll_et_s=c.preroll,
                           first_et_s=start, last_et_s=stop, first_utc=sp.et2utc(start, "ISOC", 6),
                           last_utc=sp.et2utc(stop, "ISOC", 6), minus_label_ms=errors,
                           mid_center_m=x.tolist(), mid_camera_to_moon=y.tolist(),
                           mid_lat_lon_e_deg=[lat, lon], minus_web_deg=diff,
                           ds_esu_m=ds.tolist(), dl_esu_m=dl.tolist(),
                           incidence_emission_phase_deg=angles, minus_web_angles_deg=err_ang,
                           roundtrip_max_px=max(rt))
    return result


def solve(pb, cams, a, b, u, v):
    r1, r2 = cams[a].ray(*u), cams[b].ray(*v)
    p, gap, angle = pb.triangulate(r1, r2)
    # Independently solve perpendicular-distance normal equations.
    m, n = (np.eye(3)-np.outer(r.direction, r.direction) for r in (r1, r2))
    q = np.linalg.solve(m+n, m @ r1.center + n @ r2.center)
    require(np.linalg.norm(p-q) < 1e-6, "two-ray solver discrepancy")
    return p, gap, angle


def intersect(pb, cams, strips, ties, year):
    pair = PAIRS[year]
    base = pb.geocentric(*DEV["center_lat_lon_e_deg"], R)
    axes = basis(base)
    out = []
    for i, r in enumerate(ties, 1):
        if [r["view1"], r["view2"]] != pair:
            continue
        u, v = [np.array([float(r["sample"+j]), float(r["line"+j])]) for j in "12"]
        a, b = pair
        p, gap, angle = solve(pb, cams, a, b, u, v)
        lat, lon, radius = pb.geographic(p)
        e, s, _ = (p-base) @ axes
        r1, r2 = [np.subtract(cams[pid].project(p), uv) for pid, uv in zip(pair, (u, v))]
        out.append(dict(tie_id=i, year=year, valid_dn=int(valid(strips[a], u) and valid(strips[b], v)),
                        lat_deg=lat, lon_e_deg=lon, height_m=radius-R, east_m=e, south_m=s,
                        distance_m=math.hypot(e, s), gap_m=gap, angle_deg=angle,
                        pred_minus_obs_s1_px=r1[0], pred_minus_obs_l1_px=r1[1],
                        pred_minus_obs_s2_px=r2[0], pred_minus_obs_l2_px=r2[1],
                        reproj1_px=np.linalg.norm(r1), reproj2_px=np.linalg.norm(r2)))
    require(len(out) == 101, "tie count")
    return out


def anchor(primary):
    require(all(p["year"] == "2011" for p in primary), "2011 only")
    good = [p for p in primary if p["valid_dn"] and p["distance_m"] <= 384 and
            p["gap_m"] <= 50 and p["angle_deg"] >= 10]
    use = sorted(good, key=lambda p: p["distance_m"])[:9]
    require(len(use) >= 3, "too few primary rays for anchor")
    h = np.array([p["height_m"] for p in use])
    z = float(np.median(h))
    leave = [float(np.median(np.delete(h, i))) for i in range(len(h))]
    return dict(height_m=z, n_available=len(good), tie_ids=[p["tie_id"] for p in use],
                heights_m=h.tolist(), max_distance_m=use[-1]["distance_m"],
                nmad_m=1.4826*np.median(abs(h-z)), leave_one_out_m=[min(leave), max(leave)])


def transfer(pb, cams, strips, tracks):
    out = []
    for row in tracks:
        obs = {p: np.array([float(row[p+"_sample"]), float(row[p+"_line"])]) for p in PIDS}
        p, gap, _ = solve(pb, cams, *PIDS[:2], *(obs[k] for k in PIDS[:2]))
        q, gap2, _ = solve(pb, cams, *PIDS[2:], *(obs[k] for k in PIDS[2:]))
        e, s, h = (q-p) @ basis(p)
        for pid in PIDS[2:]:
            uv = cams[pid].project(p)
            ds, dl = obs[pid]-uv
            out.append(dict(track_id=int(row["track_id"]), edges=int(row["edges"]), target=pid,
                            gap11_m=gap, gap10_m=gap2, valid_pred_dn=int(valid(strips[pid], uv)),
                            pred_sample=uv[0], pred_line=uv[1], obs_minus_pred_s_px=ds,
                            obs_minus_pred_l_px=dl, error_px=math.hypot(ds, dl),
                            east10_minus11_m=e, south10_minus11_m=s, up10_minus11_m=h))
    require(len(out) == 196, "all 98 tracks required")
    return out


def diagnostic_shift(pb, cams, strips, ties, primary, rule):
    """A single exploratory relative line shift. Never alters original camera objects."""
    a, b = PAIRS["2011"]

    def fold(p):
        l = float(ties[p["tie_id"]-1]["line1"])
        if l < rule["fit_line1_before"]:
            return "fit"
        return "check" if l >= rule["check_line1_from"] else "buffer"

    fits = [p for p in primary if fold(p) == "fit"]
    require(len(fits) >= 3, "not enough 2011 fit points")
    delta = float(np.median([(p["pred_minus_obs_l2_px"]-p["pred_minus_obs_l1_px"])/2 for p in fits]))

    class Shifted:
        def __init__(self, camera, shift):
            self.cam, self.shift = camera, shift

        def ray(self, s, l):
            return self.cam.ray(s, l-self.shift)

        def project(self, xyz):
            s, l = self.cam.project(xyz)
            return s, l+self.shift

    adjusted = {a: Shifted(cams[a], delta), b: Shifted(cams[b], -delta)}
    changed = intersect(pb, adjusted, strips, ties, "2011")
    for p, q in zip(primary, changed, strict=True):
        q.update(fold=fold(p), dz_vs_raw_m=q["height_m"]-p["height_m"], raw_gap_m=p["gap_m"],
                 raw_reproj1_px=p["reproj1_px"], raw_reproj2_px=p["reproj2_px"])
    report = dict(add_to_projected_line_px={a: delta, b: -delta})
    for key in ("fit", "buffer", "check"):
        group = [p for p in changed if p["fold"] == key]
        report[key] = dict(n=len(group), **{k: stats([p[k] for p in group]) for k in (
            "raw_gap_m", "gap_m", "raw_reproj1_px", "raw_reproj2_px", "reproj1_px",
            "reproj2_px", "dz_vs_raw_m")}) if group else dict(n=0)
    return report, changed


def check_reserve(pb, cams, table):
    """Geometry only. Do not read or produce held-out image samples."""
    grid, guard = SEAL["grid_m"], SEAL["buffer_px"]
    center = pb.geocentric(*SEAL["center_lat_lon_e_deg"], R)
    axes, half = basis(center), grid["patch_half_width_m"]
    def span(k):
        a, b, step = grid[k+"_first_last_step"]
        return range(a, b+1, step)
    levels = np.linspace(*SEAL["height_envelope_m"], 7)
    samples, ids = [], []
    for y in span("south"):
        for x in span("east"):
            lat, lon, _ = pb.geographic(center+axes@[x, y, 0])
            ids.append(dict(site_id=len(ids)+1, east_m=x, south_m=y, lat_deg=lat, lon_e_deg=lon))
            for dx, dy in ((0, 0), (-half, -half), (-half, half), (half, -half), (half, half)):
                for z in levels:
                    samples.append(center+axes@[x+dx, y+dy, z])
    require(len(ids) == grid["sites"], "sealed site count")
    summary = dict(sites=len(ids), height_levels_m=levels.tolist(), samples_per_view=len(samples), views={})
    for pid, c in cams.items():
        uv = np.array([c.project(p) for p in samples])
        require(np.isfinite(uv).all(), pid)
        (s0, l0), (s1, l1) = uv.min(0), uv.max(0)
        old_lo, old_hi = (int(table[pid][k]) for k in ("first_line", "stop_line"))
        first, stop = math.floor(l0)-guard, math.ceil(l1)+guard+1
        sep = max(old_lo-stop, first-old_hi)
        in_frame = s0-guard >= 24 and s1+guard <= 5023 and first >= 0 and stop <= c.nl
        summary["views"][pid] = dict(sample_extent=[s0, s1], line_extent=[l0, l1],
            reserved_rows=[first, stop], clear_lines_beyond_guard=sep,
            inside_with_guard=bool(in_frame), passes_geometry=bool(sep >= 0 and in_frame))
    summary["all_pass"] = all(z["passes_geometry"] for z in summary["views"].values())
    return summary, ids
