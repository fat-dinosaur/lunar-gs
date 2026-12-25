"""Fixed-coordinate, height-only field-of-view and local Jacobian checks."""
import argparse
import csv
from functools import lru_cache
import io
import json
from pathlib import Path

if __package__:
    from .runtime import CACHE, HERE, R, PIDS, check, esu, jacobian, np, pair, project, world
else:
    from runtime import CACHE, HERE, R, PIDS, check, esu, jacobian, np, pair, project, world

RULES = json.loads((HERE/"track_plan.json").read_text(encoding="utf-8"))


def coordinates(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = [dict(date=row["date"], row=row["row"], utc=row["utc"],
                     lon_E=float(row["lon_E"]), lat_N=float(row["lat_N"])) for row in csv.DictReader(f)
                if row.get("rank", "1") == "1" and row["date"] in RULES["dates"]]
    check({d: sum(e["date"] == d for e in rows) for d in RULES["dates"]} == RULES["dates"],
          "track counts differ")
    keys = {r["date"]+"/"+r["row"] for r in rows}
    check(len(keys) == len(rows) and set(RULES["keys"]) <= keys, "duplicate/missing anchors")
    return rows


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for r in rows for k in r),
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue()


def publish(name, obj, verify):
    text = csv_text(obj) if name.endswith(".csv") else json.dumps(
        obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)+"\n"
    if verify:
        check(text == (HERE/name).read_text(encoding="utf-8"), "different result "+name)
    else:
        CACHE.mkdir(exist_ok=True, parents=True)
        (CACHE/name).write_text(text, encoding="utf-8", newline="\n")


def clearance(cams, lon, lat, h):
    views = project(cams, lon, lat, h)
    margins = []
    for pid, r in views.items():
        if not r["inside"]:
            return -1.
        s, l, c = r["sample"], r["line"], cams[pid]
        margins.extend((s-c.span[0]+.5, c.span[1]-.5-s, l+.5, c.nl-.5-l))
    return min(margins)


def windows(heights, feasible, tol=.1):
    """All detected runs. At each changing boundary return its known feasible side."""
    valid = [feasible(h) for h in heights]
    intervals = []
    start = heights[0] if valid[0] else None
    for i in range(len(heights)-1):
        if valid[i] == valid[i+1]:
            continue
        a, b = heights[i:i+2]
        while b-a > tol:
            mid = (a+b)/2.
            if feasible(mid) == valid[i]:
                a = mid
            else:
                b = mid
        if valid[i]:
            intervals.append([start, a])
            start = None
        else:
            start = b
    if valid[-1]:
        intervals.append([start, heights[-1]])
    return intervals, sum(valid)


def sample_ranges(cams, lon, lat, bounds=(-11000., 11000.), step=250., margins=(0., 64.), tol=.1):
    lo, hi = map(float, bounds)
    check(np.isfinite([lo, hi, step, tol, *margins]).all() and -R < lo < hi and step > 0
          and tol > 0 and min(margins) >= 0, "bad sampling interval")
    count = int(np.ceil((hi-lo)/step))
    levels = np.linspace(lo, hi, count+1).tolist()
    f = lru_cache(maxsize=None)(lambda h: clearance(cams, lon, lat, h))
    sampled = [f(z) for z in levels]
    out = {}
    for m in margins:
        def feasible(h):
            return f(h) >= m if m == 0. else f(h) > m
        intervals, n = windows(levels, feasible, tol)
        coarse = levels[::2]
        if coarse[-1] != hi:
            coarse.append(hi)
        comparison, _ = windows(coarse, feasible, tol)
        same = (len(comparison) == len(intervals) and
                all(abs(a-b) <= tol for x, y in zip(comparison, intervals) for a, b in zip(x, y)))
        out[int(m) if float(m).is_integer() else m] = dict(
            intervals=intervals, samples=n, total=len(sampled), coarse_agrees=same)
    return out


def local_test(cams, point):
    """Use exact pinhole scan intersections as synthetic checks, never measured tie points."""
    cc = [cams[p] for p in PIDS]
    b = np.array([c.project(point) for c in cc])
    check(all(c.inside(*v) for c, v in zip(cc, b)), "zero height not visible")
    A = np.vstack([jacobian(c, point, RULES["jacobian_halfstep_m"]) for c in cc])
    pinv = np.linalg.pinv(A)
    v = A[:, 2] - A[:, :2]@np.linalg.lstsq(A[:, :2], A[:, 2], rcond=None)[0]
    axes = esu(point)
    _, gap, angle = cams.model.triangulate(*(c.ray(*uv) for c, uv in zip(cc, b)))
    good_radius = 0
    diagnostics = []
    max_px, max_z, complete = 0., 0., True
    n = RULES["ring_azimuth_count"]
    for radius in RULES["linearization_radii_m"]:
        for azimuth in 2*np.pi*np.arange(n)/n:
            for z in RULES["test_z_m"]:
                xyz = np.array([radius*np.cos(azimuth), radius*np.sin(azimuth), z])
                q = point+axes@xyz
                try:
                    exact = np.array([c.project(q) for c in cc])
                except ValueError:
                    complete = False
                    continue
                if not all(c.inside(*uv) for c, uv in zip(cc, exact)):
                    complete = False
                    continue
                delta = (exact-b).ravel()
                diff = (delta-A@xyz).reshape(2, 2)
                max_px = max(max_px, float(np.linalg.norm(diff, axis=1).max()))
                max_z = max(max_z, abs(float((pinv@delta)[2]-z)))
        if (complete and max_px*RULES["safety_multiplier"] <= RULES["threshold_px"]
                and max_z*RULES["safety_multiplier"] <= RULES["threshold_m"]):
            good_radius = radius
        diagnostics.append([radius, max_px, max_z, complete])
    return dict(center_m=point.tolist(), axes_esu=axes.tolist(), A_px_m=A.tolist(),
                b_px=b.ravel().tolist(), angle_deg=angle, zero_closure_gap_m=gap,
                condition=float(np.linalg.cond(A)), z_noise_m_per_px=float(np.linalg.norm(pinv[2])),
                z_observability_px_per_m=float(np.linalg.norm(v)), max_tested_radius_m=good_radius,
                cumulative_checks=diagnostics)


def main(shared, path, verify):
    check(RULES["step_m"] * 2 == RULES["secondary_grid_step_m"], "invalid second step")
    sample_count = int(np.ceil(np.ptp(RULES["height_span_m"])/RULES["step_m"])) + 1
    coords = coordinates(path)
    results, lin, summary = [], {}, {}
    with pair(shared) as cams:
        for index, entry in enumerate(coords):
            key = entry["date"]+"/"+entry["row"]
            lon, lat = entry["lon_E"], entry["lat_N"]
            obj = dict(**entry, anchor=int(key in RULES["keys"]))
            ranges = sample_ranges(cams, lon, lat, RULES["height_span_m"], RULES["step_m"],
                                   RULES["windows_px"], RULES["refine_tolerance_m"])
            for m, a in ranges.items():
                obj[f"windows_{m}_m"] = json.dumps(a["intervals"], separators=(",", ":"))
                obj[f"n_{m}"] = a["samples"]
                obj[f"stable_{m}"] = int(a["coarse_agrees"])
            obj["zero_valid"] = int(clearance(cams, lon, lat, 0.) >= 0.)
            if obj["zero_valid"]:
                diag = local_test(cams, world(lon, lat))
                lin[key] = diag
                obj.update({k: diag[k] for k in ("angle_deg", "condition", "z_noise_m_per_px",
                                                  "z_observability_px_per_m", "max_tested_radius_m")})
                for j, pid in enumerate(PIDS):
                    obj[f"sample_{pid}"], obj[f"line_{pid}"] = diag["b_px"][2*j:2*j+2]
            results.append(obj)
            if (index+1) % 20 == 0:
                print(index+1, "points", flush=True)
    for date in ("all", *RULES["dates"]):
        rows = [v for v in results if date == "all" or date == v["date"]]
        stats = dict(n=len(rows), nominal=sum(v["zero_valid"] for v in rows))
        for m in RULES["windows_px"]:
            k = f"windows_{m}_m"
            stats[f"any_{m}"] = sum(v[f"n_{m}"] > 0 for v in rows)
            stats[f"all_{m}"] = sum(v[f"n_{m}"] == sample_count for v in rows)
            stats[f"coarse_agreement_{m}"] = sum(v[f"stable_{m}"] for v in rows)
            stats[f"disconnected_{m}"] = sum(len(json.loads(v[k])) > 1 for v in rows)
            stats[f"zero_{m}"] = sum(any(a <= 0 <= b for a, b in json.loads(v[k])) for v in rows)
            if stats[f"zero_{m}"] == len(rows):
                spans = [next((a, b) for a, b in json.loads(v[k]) if a <= 0 <= b) for v in rows]
                stats[f"common_around_zero_{m}_m"] = [max(a for a, b in spans), min(b for a, b in spans)]
        for r in RULES["linearization_radii_m"]:
            stats[f"affine_{r}"] = sum(v.get("max_tested_radius_m", -1) >= r for v in rows)
        for field in ("angle_deg", "condition", "z_noise_m_per_px", "z_observability_px_per_m"):
            values = [v[field] for v in rows if field in v]
            stats[field+"_min_median_max"] = np.percentile(values, [0, 50, 100]).tolist() if values else None
        summary[date] = stats
    publish("track_windows.csv", results, verify)
    publish("linearization.json", lin, verify)
    publish("track_summary.json", summary, verify)
    print(summary["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--coordinates", type=Path, default=HERE/"track_windows.csv")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    main(args.shared, args.coordinates, args.verify)
