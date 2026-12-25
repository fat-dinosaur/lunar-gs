"""Public reproducibility check. Standard library, no SPICE, cache or network."""
from collections import Counter
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rows(file):
    with (HERE/file).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def get(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def compare_probes():
    cfg = get("plan.json")
    limit = cfg["checks"]
    a, b = get("geometry.json"), get("cspice_geometry.json")
    require(a["engine"] == "direct" and b["engine"] == "cspice" and b["cspice_sincpt_run"], "readers")
    for key in ("frame", "radius_m", "first_committed"):
        require(a[key] == b[key], key)
    left, right = rows("geometry_samples.csv"), rows("cspice_geometry_samples.csv")
    keys = "mode probe lon_E lat_N height_m ok1 reason1 ok2 reason2".split()
    counts, pos, derivatives = Counter(), [], []
    diffs = {}
    for x, y in zip(left, right, strict=True):
        require(x.keys() == y.keys() and all(x[k] == y[k] for k in keys), "probe identity or mask")
        counts[x["mode"]] += 1
        for j in ("1", "2"):
            u, v = "s"+j, "l"+j
            pos.append(math.hypot(float(x[u])-float(y[u]), float(x[v])-float(y[v])))
            if x["ok"+j] == "1":
                su, lv = "ds"+j+"_dh", "dl"+j+"_dh"
                derivatives.append(math.hypot(float(x[su])-float(y[su]), float(x[lv])-float(y[lv])))
        for k in x.keys()-set(keys):
            require(bool(x[k]) == bool(y[k]), "missing probe value")
            if x[k]:
                d = abs(float(x[k])-float(y[k]))
                require(math.isfinite(d), "nonfinite probe")
                diffs[k] = max(diffs.get(k, 0.), d)
    require(len(counts) == 4 and set(counts) == set(a["modes"]) == set(b["modes"])
            and set(counts.values()) == {110} and max(pos) <= limit["max_roundtrip_px"], "probes")
    segments = []
    for name, mode in b["modes"].items():
        tests = mode["checks"]
        require(tests["n_intercepts"] == 30, "independent checks")
        for k in ("max_sincpt_m", "max_roundtrip_px", "max_attitude_diff",
                  "max_synthetic_closure_m", "max_utc_edge_ms", "max_sclk_edge_ms"):
            require(0 <= tests[k] <= limit[k], k)
        for pid in cfg["products"]:
            src, dst = (r["modes"][name]["cameras"][pid] for r in (a, b))
            for k in ("first_last_et_s", "edges_minus_utc_tags_ms", "edges_minus_sclk_tags_ms"):
                d = max(abs(x-y) for x, y in zip(src[k], dst[k], strict=True))
                diffs[k] = max(diffs.get(k, 0.), d)
            for obj in ("-85", "-85000", "-85610"):
                u, v = (r["intervals"][obj] for r in (src, dst))
                # Direct reports the selected DAF segment, CSPICE the connected coverage window.
                require(u["file"] == v["file"] and 0 < u["margin_s"] <= v["margin_s"]+1.e-6, "coverage")
                segments.append((name, pid, obj, u["margin_s"], v["margin_s"]))
            pose = mode["versus_direct"]["poses"][pid]
            require(pose["max_translation_m"] <= limit["max_sincpt_m"]
                    and math.radians(pose["max_rotation_arcsec"]/3600) <= limit["max_attitude_diff"],
                    "pose")
        probe = mode["versus_direct"]["probes"]
        require(probe["support_changes"] == 0 and probe["max_shift_px"] <= limit["max_roundtrip_px"],
                "shift")
    require(len(segments) == 24, "coverage pairs")
    primary = {k: [min(r[j] for r in segments if r[0] == "grail_v02_pds3" and r[2] == k) for j in (3, 4)]
               for k in ("-85", "-85000", "-85610")}
    return dict(probes=len(left), view_predictions=len(pos), valid_derivatives=len(derivatives),
                primary_min_margin_s_single_segment_vs_union=primary,
                max_csv_shift_px=max(pos), max_csv_derivative_shift_px_per_m=max(derivatives),
                max_abs_changes=dict(sorted(diffs.items())))


def compare_sites():
    a = rows("station_windows.csv")
    b = rows("cspice_deltas.csv")
    src, dst = get("station_summary.json")["all"], get("cspice_sites.json")
    cfg = get("plan.json")
    limits = cfg["checks"]
    require(len(a) == len(b) == 436, "stations")
    for x, y in zip(a, b, strict=True):
        require((x["site"], x["orbit"]) == (y["site"], y["orbit"]), "station order")
    for k, field in dst["deltas"].items():
        data = [float(r[k]) for r in b]
        require(len(data) == field["n"] == 436 and max(map(abs, data)) == field["max_abs"],
                "delta summary "+k)
        if k.startswith("windows_"):
            require(field["max_abs"] <= cfg["sites"]["refine_m"], "interval")
        if k.startswith(("seed_shift_", "max_grid_shift_")):
            require(field["max_abs"] <= limits["max_roundtrip_px"], "pixel threshold")
    for key in src:
        if not key.endswith("_min_median_max"):
            require(src[key] == dst["all"][key], "counts "+key)
    require(dst["n_center_layers"] == 436*89 and dst["n_gridded_view_positions"] == 436*89*5*2
            and dst["n_discrete_mask_changes"] == dst["n_per_view_mask_changes"] == 0, "scope")
    for pid in cfg["products"]:
        scan = dst["scans"][pid]
        require(scan["clock_s"]["n"] == 52224 and scan["clock_s"]["max_abs"] < 1.e-6
                and scan["origin_m"]["max"] <= limits["max_sincpt_m"]
                and scan["rotation_rad"]["max"] <= limits["max_attitude_diff"], "line poses")
    return dict(stations=len(b), full_scan_lines=sum(s["clock_s"]["n"] for s in dst["scans"].values()),
                grid_max_px=max(dst["deltas"][f"max_grid_shift_{j}_px"]["max"] for j in (1, 2)),
                interval_endpoint_max_m=max(v["max_abs"] for k, v in dst["deltas"].items()
                                            if k.startswith("windows_")))


if __name__ == "__main__":
    print(json.dumps(dict(probes=compare_probes(), sites=compare_sites()), indent=2, allow_nan=False))
