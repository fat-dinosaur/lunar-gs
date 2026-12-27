"""Instrument, orbit, coverage and line-time diagnostics on metadata only."""
from datetime import datetime
import numpy as np
from scipy.spatial.transform import Rotation

from pinned import CACHE, SOURCE, KERNELS, FRAME, require, digest
from runtime import LABELS, MANIFEST, pair, sp, world
from optics import check_optics


def coverage(cams, c):
    """TDB seconds for one continuous component per required object. Zero CK tolerance."""
    key, paths = KERNELS[cams.day], cams.paths
    cal = paths[key["lrolc"][0]]
    orbit = paths[key["lrorg"][0]]
    bus = paths["bus_"+cams.day+".bc"]
    windows = {}
    for name, idx in ((cal, c.id), (bus, -85000)):
        windows[idx] = sp.ckcov(name, idx, False, "INTERVAL", 0., "TDB")
    windows[-85] = sp.spkcov(orbit, -85)
    for idx in (3, 10, 301):
        windows[idx] = sp.spkcov(paths["de421.bsp"], idx)
    windows[31006] = sp.utils.support_types.SPICEDOUBLE_CELL(512)
    sp.pckcov(paths["moon_pa_de421_1900_2050.bpc"], 31006, windows[31006])
    return {k: [sp.wnfetd(w, i) for i in range(sp.wncard(w))] for k, w in windows.items()}


def timing(cams, c):
    meta = cams.metadata[c.pid]
    ms = float(meta["LINE_EXPOSURE_DURATION"].split()[0])
    hdr = LABELS[c.pid]["ms"]
    edges = np.array([c.et(-.5), c.et(c.nl-.5)])
    tags = ("START", "STOP")
    utc = np.array([sp.str2et(meta[k+"_TIME"].removesuffix("Z")) for k in tags])
    clock = np.array([sp.scs2e(-85, meta["SPACECRAFT_CLOCK_"+k+"_COUNT"]) for k in tags])
    margins = {}
    for key, spans in coverage(cams, c).items():
        matches = [(a, b) for a, b in spans if a <= edges[0] < edges[1] <= b]
        require(len(matches) == 1, f"gap for {key} {c.pid}")
        a, b = matches[0]
        margins[str(key)] = [edges[0]-a, b-edges[1]]
    for v in [-.5, (c.nl-1)/2, c.nl-.5]:
        obs, rot = c.pose(v)
        require(np.isfinite(obs).all() and np.linalg.det(rot) > 0 and
                np.abs(rot.T@rot-np.eye(3)).max() <= 1e-10, "pose")
    du, dc = (edges-utc)*1000., (edges-clock)*1000.
    return dict(ok=bool(max(abs(du)) <= 1. and max(abs(dc)) <= .15),
                utc=[meta[k+"_TIME"] for k in tags],
                sclk=[meta["SPACECRAFT_CLOCK_"+k+"_COUNT"] for k in tags],
                preroll=meta["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"], exposure_ms=ms,
                period_ms=c.period*1000., edge_et_s=edges.tolist(), edge_minus_utc_ms=du.tolist(),
                edge_minus_sclk_ms=dc.tolist(), coverage_margins_s=margins,
                hdr_stop_drift_lines=(hdr/ms-1)*(c.nl+1024))


def raw_rotation(cams, c):
    """Compare independent SO(3) interpolation of original CK3 bytes with the rebuilt CK."""
    info = MANIFEST["dates"][cams.day]["lrosc"]
    m, = [row for row in info["arrays"] if c.pid in row["pids"]]
    i, j = m["inclusive"]
    raw = CACHE/f"{KERNELS[cams.day]['lrosc'][0]}.{i}.{j-i+1}"
    require(digest(raw) == m["sha256"], "original array")
    data = np.fromfile(raw, dtype=info["endian"]+"f8")
    n = m["count"]
    t = data[7*n:8*n].astype(float)
    q = data[:7*n].reshape(n, 7)[:, [1, 2, 3, 0]].astype(float)
    err, speeds = [], []
    for v in np.linspace(-.5, c.nl-.5, 51):
        et = c.et(float(v))
        ticks = sp.sce2c(-85, et)
        j = np.searchsorted(t, ticks, side="right")-1
        require(0 <= j < n-1, "time outside CK")
        a, b = Rotation.from_quat(q[j:j+2])
        f = (ticks-t[j])/(t[j+1]-t[j])
        est = (a*Rotation.from_rotvec(f*(a.inv()*b).as_rotvec())).as_matrix()
        ref = sp.ckgp(-85000, ticks, 0., "J2000")[0]
        err.append(float(np.abs(est-ref).max()))
        state = sp.spkezr("-85", et, FRAME, "NONE", "MOON")[0]
        up = state[:3]/np.linalg.norm(state[:3])
        east = np.array([-up[1], up[0], 0.])
        north = np.cross(up, east/np.linalg.norm(east))
        speeds.append(float(1000.*north@state[3:]))
    return dict(n=len(err), max_rotation_diff=max(err),
                max_raw_squared_norm_error=float(np.max(abs(np.sum(q*q, axis=1)-1))),
                north_velocity_m_s=[min(speeds), max(speeds)],
                track=("A" if min(speeds) > 0 else "D" if max(speeds) < 0 else None))


def corners(o, row):
    # Raw labels, diagnostic comparison only. Neither swap axes nor estimate corrections.
    measured = np.array([world(*o["corners"][k]) for k in ("ul", "ur", "lr", "ll")])
    catalog = np.array([world(*p) for p in row["corners"]])
    return np.linalg.norm(measured-catalog, axis=1).tolist()


def camera_checks(cams):
    out = {}
    for c in cams.values():
        row = SOURCE["images"][c.pid]
        clock = timing(cams, c)
        rot = raw_rotation(cams, c)
        o = check_optics(sp, c)
        failures = list(o["errors"])
        if not clock["ok"]:
            failures.append("time")
        if rot["max_rotation_diff"] > 1.e-10:
            failures.append("CK_interpolation")
        if not rot["track"] or not o["scan"] or rot["track"] != o["scan"][0]:
            failures.append("orbit_vs_ground_scan")
        if row["flight"] != o["flight"]:
            failures.append("flight_direction")
        out[c.pid] = dict(failures=failures, timing=clock, bus=rot, optics=o,
                          catalog_track_agrees=row["track"] == rot["track"],
                          catalog_corner_distance_m=corners(o, row) if o["ok"] else None)
    return out


def identities(site, checks):
    pids = SOURCE["sites"][site]["pids"]
    rows = [SOURCE["images"][p] for p in pids]
    times = [datetime.fromisoformat(checks[p]["timing"]["utc"][0]) for p in pids]
    orbits = [r["orbit"] for r in rows]
    require(orbits == SOURCE["sites"][site]["orbits"], "orbit ids")
    require(len({r["source"] for r in SOURCE["images"].values()}) == 8 and
            len({r["orbit"] for r in SOURCE["images"].values()}) == 8, "multiple use")
    dt = [(times[i+1]-times[i]).total_seconds()/3600 for i in (0, 2)]
    gap = (times[2]-times[1]).total_seconds()/86400
    failures = [p for p in pids if checks[p]["failures"]]
    if gap < 180 or pids[0][-2:] == pids[2][-2:]:
        failures.append("cross_epoch")
    for i, h in zip((0, 2), dt):
        a, b = pids[i:i+2]
        if not (0 < h <= 10 and 1 <= orbits[i+1]-orbits[i] <= 4 and a[-2:] == b[-2:] and
                all(rows[i][k] == rows[i+1][k] for k in ("track", "flight", "sun")) and
                checks[a]["bus"]["track"] == checks[b]["bus"]["track"]):
            failures.append("pair_"+a)
    return dict(delta_hr=dt, minimum_separation_days=gap, failures=failures)


if __name__ == "__main__":
    for site in SOURCE["sites"]:
        result = {}
        for epoch in "AB":
            with pair(site, epoch) as cams:
                result.update(camera_checks(cams))
        for p, obj in result.items():
            t = obj["timing"]
            print(p, obj["failures"], obj["catalog_track_agrees"], obj["bus"]["track"],
                  *[round(x, 6) for x in t["edge_minus_utc_ms"]+t["edge_minus_sclk_ms"]],
                  obj["bus"]["max_rotation_diff"])
        print(site, identities(site, result))
