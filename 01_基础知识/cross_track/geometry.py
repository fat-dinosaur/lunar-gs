"""Read only the three allowed UTC/position subsets. No height, imagery or daily data."""
from dataclasses import dataclass
from datetime import datetime
import hashlib
from pathlib import Path

import numpy as np
from numpy.linalg import norm

DAYS = ("20080312", "20080629", "20080326")
COUNTS = (53, 53, 48)
HEADER = "rank,date,row,utc,lon_E,lat_N,east_km,north_km,extra_margin_km,arc_distance_km"


@dataclass
class Pass:
    date: str
    east: np.ndarray
    north: np.ndarray
    time: np.ndarray
    digest: str


def load(path):
    path = Path(path)
    if path.name.lower() != "utxy.csv":
        raise ValueError("use the filtered position file")
    block = {k: [] for k in DAYS}
    with path.open(encoding="utf-8-sig", newline="") as f:
        if f.readline().rstrip("\r\n") != HEADER:
            raise ValueError("unexpected schema")
        for line in f:
            day = line.split(",", 2)[1]
            if day not in block:
                continue
            fields = line.rstrip("\r\n").split(",")
            block[day].append(fields[3:8])
    out = []
    for day, n in zip(DAYS, COUNTS, strict=True):
        rows = block[day]
        if len(rows) != n:
            raise ValueError(f"{day}: expected {n} filtered coordinates")
        rows.sort()
        t = [datetime.fromisoformat(row[0]) for row in rows]
        assert all(v.strftime("%Y%m%d") == day for v in t)
        elapsed = np.array([(v-t[0]).total_seconds() for v in t])
        assert min(np.diff(elapsed)) > 0
        lon, lat, x, y = np.array([r[1:] for r in rows], float).T
        assert np.isfinite([lon, lat, x, y]).all()
        assert np.all(np.sign(np.diff(y)) == np.sign(np.diff(lat)))
        assert np.all(np.diff(y) > 0) or np.all(np.diff(y) < 0)
        order = np.argsort(y)
        data = "".join(",".join(row)+"\n" for row in rows)
        out.append(Pass(day, x[order], y[order], elapsed[order],
                        hashlib.sha256(data.encode("ascii")).hexdigest()))
    return out


def chords(s, H=6., tolerance=.9):
    """Fixed triples, chosen without elevation labels or error screening."""
    if min(np.diff(s)) <= 0 or H <= tolerance or tolerance < 0:
        raise ValueError("need increasing north coordinate and valid scale")
    items = []
    for j, pos in enumerate(s):
        a, b = [int(np.argmin(abs(s-pos-h))) for h in (-H, H)]
        left, right = pos-s[a], s[b]-pos
        if abs(left-H) > tolerance or abs(right-H) > tolerance:
            continue
        v = np.zeros(len(s))
        v[a], v[j], v[b] = right/(left+right), -1., left/(left+right)
        items.append((v, (a, j, b)))
    C = np.stack([item[0] for item in items])
    idx = np.array([item[1] for item in items])
    np.testing.assert_allclose(C@np.c_[np.ones(len(s)), s], 0., atol=1e-12, rtol=0)
    return C, idx


def orth(columns):
    u, s, _ = np.linalg.svd(columns, full_matrices=True)
    rank = int(sum(s > 1e-11*s[0]))
    return u[:, rank:].T


def summary(p):
    x, s, t = p.east, p.north, p.time
    n = len(s)
    affine = np.c_[np.ones(n), s]
    P = orth(affine)
    modes = []
    rows = {}
    for H in (3., 6., 12.):
        C, idx = chords(s, H)
        modes.append(C)
        widths = s[idx[:, 2]]-s[idx[:, 0]]
        dt = abs(np.diff(t[idx], axis=1))
        np.testing.assert_array_equal(dt, np.full_like(dt, 2*H/3))
        rows[str(int(H))] = dict(chords=len(C), rank=np.linalg.matrix_rank(C), lag_s=dt[0, 0],
                                 spans_km=[min(widths), np.median(widths), max(widths)],
                                 centre_coverage_km=np.ptp(s[idx[:, 1]]),
                                 active_points=len(np.unique(idx)))
    combined = np.vstack(modes)
    projected = orth(np.vstack([combined, affine.T]).T)
    # Exploratory diagnostic after observing that all three lags are even.
    parity = np.cos(np.pi*t)
    invisible = np.c_[affine, affine*parity[:, None]]
    assert np.linalg.matrix_rank(invisible) == 4 and len(projected) == 2
    np.testing.assert_allclose(combined@invisible, 0., atol=1e-10)
    h = P.T@(P@parity)
    h *= np.sqrt(n)/norm(h)
    assert max(abs(combined@h)) < 1e-9
    hidden = dict(all_chord_max_m=max(abs(combined@h)), full_rms_m=norm(P@h)/np.sqrt(n),
                  peak_m=max(abs(h)), peak_slope_m_km=max(abs(np.diff(h)/np.diff(s))))
    # Consecutive triples span every affine-invariant contrast without gap filling.
    short = np.zeros((n-2, n))
    for j in range(n-2):
        l, r = np.diff(s[j:j+3])
        short[j, j:j+3] = [r/(l+r), -1., l/(l+r)]
    assert np.linalg.matrix_rank(short) == n-2
    np.testing.assert_allclose(short@affine, 0., atol=1e-12)
    # Two local tests at opposite sides of the pass suffice to remove the parity null.
    extended = np.vstack([combined, short[0], short[-1]])
    assert np.linalg.matrix_rank(extended) == n-2
    hidden["extended_rank"] = np.linalg.matrix_rank(extended)
    hidden["short_peak_m"] = max(abs(short@h))
    rate = np.polyfit(s, x, 1)
    return dict(n=n, ascending=bool(t[-1] > t[0]), length_km=np.ptp(s),
                step_km=np.median(np.diff(s)), max_gap_km=max(np.diff(s)),
                missing_seconds=int(np.rint(np.ptp(t)))-n+1,
                east_drift_km=np.ptp(x), east_per_north=rate[0],
                east_line_resid_max_m=max(abs(x-np.polyval(rate, s)))*1000,
                full_invariant_rank=len(P), scales=rows,
                combined_rank=np.linalg.matrix_rank(combined), extra_null=len(projected),
                invisible_example=hidden,
                time_slope_1m_s_rms_6km_m=norm(modes[1]@t)/np.sqrt(len(modes[1])))


def curvature(passes):
    """Isotropic units for xx, sqrt(2)xy, yy entries of a symmetric Hessian."""
    matrices = {"chords": [], "full": [], "full_plus_east": [], "full_plus_time": []}
    locations = np.vstack([np.c_[p.east, p.north] for p in passes])
    mid = []
    for p in passes:
        y, x = p.north, p.east-locations[:, 0].mean()
        n = len(y)
        U = np.c_[np.ones(n), y]
        H = np.c_[.5*x*x, x*y/np.sqrt(2), .5*y*y]
        C = chords(y)[0]
        matrices["chords"].append(C@H/np.sqrt(3*len(C)))
        matrices["full"].append(orth(U)@H/np.sqrt(3*n))
        matrices["full_plus_east"].append(orth(np.c_[U, x])@H/np.sqrt(3*n))
        matrices["full_plus_time"].append(orth(np.c_[U, p.time])@H/np.sqrt(3*n))
        line = np.c_[p.east, p.north]
        mid.extend(.5*(line[:-1]+line[1:]))
    out = {}
    for key, mats in matrices.items():
        system = np.vstack(mats)
        _, sv, vt = np.linalg.svd(system, full_matrices=False)
        out[key] = dict(singular_km2=sv, condition=sv[0]/sv[-1],
                        weak_hessian=vt[-1]*np.sign(vt[-1, np.argmax(abs(vt[-1]))]),
                        ratio_yy_to_xx=norm(system[:, 2])/norm(system[:, 0]))
    # Sample-free disk using only midpoints of consecutive same-pass locations.
    dist = norm(np.array(mid)[:, None]-locations, axis=-1)
    gap = np.max(np.min(dist, axis=1))
    out["empty_disk"] = dict(radius_km=gap, hidden_peak_per_unit_curvature_m=gap**2/8)
    return out
