"""Produce reproducible geometry records. No raster or measured height inputs."""
import argparse
import csv
from hashlib import sha256
import io
import json

import numpy as np

from proof import HERE, Certificate, I, geo, pair, require, rho

K = np.arange(-7, 8)
WIDTHS = np.array([0, 64, 100, 164])
D, N = np.broadcast_arrays(WIDTHS[:, None], K*256)
PIDS = tuple(geo.SOURCE["sites"]["primary"]["pids"])
GROUPS = {**{p: [p] for p in PIDS}, "A": PIDS[:2], "B": PIDS[2:], "AB": PIDS}


def table_hash(c):
    h = sha256()
    for a in (c.knots, c._p0, c._m, c._obs,
              [c.nl, *c.span, c.f, c.pitch, c.bore, c.k]):
        h.update(np.asarray(a, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def scalar(cam, e, n, h):
    p = geo.world(*geo.coordinates("primary", e, n), h)
    result = geo.locate(cam._exact, p)
    require(result is not None, "unprojectable exact point")
    return result


def spots(cert, a, b):
    """Independent pose/root probes at every corner of each stressed window."""
    views = {}
    for key, heights in (("fixed", [-11000, -1000, 0, 1000, 11000]),
                         ("edges", [a, a-.25, b, b+.25])):
        e, n = np.broadcast_arrays(np.array([-164, -164, 164, 164])[:, None],
                                    K*256+np.array([-164, 164, -164, 164])[:, None])
        h = np.stack([np.broadcast_to(z, e.shape) for z in heights])
        e, n, h = np.broadcast_arrays(e, n, h)
        q = geo.world(*geo.coordinates("primary", e, n), h)
        u, v, m = cert.c._solve(q.reshape(-1, 3))
        ref = np.array([scalar(cert.c, *p) for p in zip(e.flat, n.flat, h.flat)])
        require(np.isfinite(u+v+m), "fast solve failed")
        eligible = ref[:, 2] >= 64.01
        mask = eligible.reshape(e.shape).all(axis=1)
        continuous = ((h >= a) & (h <= b)).all(axis=1)
        views[key] = dict(n=int(e.size), failed_roots=0,
                          max_pixel_error=float(np.hypot(u-ref[:, 0], v-ref[:, 1]).max()),
                          max_margin_error=float(abs(m-ref[:, 2]).max()),
                          point_disagreement=int(np.sum((m >= 64.01) != eligible)),
                          window_disagreement=int(np.sum(continuous != mask)),
                          exact_windows_hex=[bits(v) for v in mask],
                          worst_margins_px=[float(x) for x in
                                            ref[:, 2].reshape(e.shape).min(axis=(1, 2))])
    return views


def crop(cert):
    """Keep a native 96-pixel crop fixed at each exact h=0 centre."""
    c = cert.c
    uv = np.array([scalar(c, 0, k*256, 0.)[:2] for k in K])
    left, top = (np.floor(uv).astype(int)-47).T
    require((left >= c.span[0]) & (left+95 < c.span[1]) & (top >= 0) &
            (top+95 < c.nl), "chip outside detector")
    require((left >= c.span[0]+64) & (left+95 < c.span[1]-64), "threshold out of proof")
    # Bilinear interpolation reads floor(s), floor(s)+1. Reserve .01 on each side.
    s0, s1 = I(left)+I(1.)/100, I(left+95)-I(1.)/100
    a, b = cert.support(0, K*256, [rho(c, s0), rho(c, s1)])
    _, _, v0, v1 = cert.rectangle(0, K*256, a, b)
    require((v0 > top+1) & (v1 < top+94), "row could bind before column")
    rows = []
    checks = [(0, 0, 0), (-100, 0, 0), (100, 0, 0), (0, -100, 0), (0, 100, 0),
              (0, 0, -100), (0, 0, 100)]
    checks += [(e, n, 0) for e in (-64, 64) for n in (-64, 64)]
    for i, k in enumerate(K):
        u, v, _ = np.array([scalar(c, x, k*256+y, h) for x, y, h in checks]).T
        ok = (left[i] <= u) & (u < left[i]+95) & (top[i] <= v) & (v < top[i]+95)
        rows.append(dict(pid=c.pid, k=k, sample0=left[i], line0=top[i],
                         low_m=a[i], high_m=b[i], test_hex=bits(ok),
                         span_u_px=round(float(np.ptp(u[-4:])), 5),
                         span_v_px=round(float(np.ptp(v[-4:])), 5)))
    return rows


def bits(values):
    return f"{sum(int(flag) << i for i, flag in enumerate(values)):04x}"


def combine(bounds):
    return {name: (np.maximum.reduce([bounds[p][0] for p in members]),
                   np.minimum.reduce([bounds[p][1] for p in members]))
            for name, members in GROUPS.items()}


def domains(bounds):
    rows, results = [], {}
    for name, (a, b) in bounds.items():
        results[name] = {}
        for w, d in enumerate(WIDTHS):
            m, n = float(a[w].max()), float(b[w].min())
            require(m < 0 < n, "no common zero")
            results[name][str(d)] = [m, n]
            for i, k in enumerate(K):
                rows.append(dict(group=name, half_m=d, k=k, low_m=a[w, i], high_m=b[w, i]))
    return rows, results


def masks(bounds):
    """Compress consecutive equal 15-bit masks on the full ten-metre height grid."""
    out = []
    for j, d in enumerate(WIDTHS):
        prev = None
        for h in range(-11000, 11001, 10):
            attrs = {key: bits((a[j] <= h) & (h <= b[j])) for key, (a, b) in bounds.items()}
            if prev != attrs:
                out.append(dict(half_m=d, first_m=h, last_m=h, **attrs))
                prev = attrs
            else:
                out[-1]["last_m"] = h
    return out


def boxes(certs, common):
    """Outward integer bounds for the floor of each coordinate (not crop start)."""
    rows = []
    for pid, cert in certs.items():
        epoch = "A" if pid in GROUPS["A"] else "B"
        for key, limits in (("local", [-1000., 1000.]), ("own", common[epoch]["164"]),
                            ("both", common["AB"]["164"])):
            low, high = limits
            a, b, c, d = cert.rectangle(164, K*256, low, high)
            for i, k in enumerate(K):
                fl = [int(np.floor(x[i])) for x in (a, b, c, d)]
                rows.append(dict(pid=pid, k=k, band=key, low_m=low, high_m=high,
                                 u_floor_min=fl[0], u_floor_max=fl[1],
                                 v_floor_min=fl[2], v_floor_max=fl[3]))
    return rows


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def run():
    report = dict(cameras={})
    certs, bounds, chips = {}, {}, []
    for epoch in "AB":
        with pair("primary", epoch) as cams:
            for pid, cam in cams.items():
                cert = certs[pid] = Certificate(cam)
                a, b = bounds[pid] = cert.support(D, N)
                detail = report["cameras"][pid] = dict(table_sha256=table_hash(cam),
                                                        signs=cert.check)
                detail["probes"] = spots(cert, a[-1], b[-1])
                chips.extend(crop(cert))
                print(pid, a[:, :].max(axis=1), b.min(axis=1), detail["probes"], flush=True)
    combined = combine(bounds)
    intervals, common = domains(combined)
    report["common_m"] = common
    print("common", {name: common[name] for name in ("A", "B", "AB")})
    report["fixed_chip_center_common_m"] = {
        name: [float(max(c["low_m"] for c in chips if c["pid"] in members)),
               float(min(c["high_m"] for c in chips if c["pid"] in members))]
        for name, members in GROUPS.items()}
    report["all_checks_ok"] = all(
        p["max_pixel_error"] < .01 and not p["point_disagreement"] and not p["window_disagreement"]
        for info in report["cameras"].values() for p in info["probes"].values())
    files = {"intervals.csv": intervals, "masks.csv": masks(combined),
             "native.csv": boxes(certs, common), "chips.csv": chips}
    text = {name: csv_text(rows) for name, rows in files.items()}
    report["csv_sha256_lf"] = {k: sha256(v.encode("ascii")).hexdigest() for k, v in text.items()}
    text["audit.json"] = json.dumps(report, allow_nan=False, indent=2)+"\n"
    return text, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    files, result = run()
    for filename, body in files.items():
        path = HERE/filename
        if not path.exists() and record:
            with path.open("x", encoding="ascii", newline="\n") as f:
                f.write(body)
        require(path.read_text("ascii") == body, "replay differs "+filename)
    print("fixed chips", result["fixed_chip_center_common_m"])
    require(result["all_checks_ok"], "scalar disagreement, see audit")
