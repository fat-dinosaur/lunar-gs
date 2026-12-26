"""R009: archival metadata, fit window extents and synthetic controls only.

No raw data paths, image readers, camera projections, altitude inputs, live job
manifests or scoring entry points. Frozen Git blobs only. All output to stdout.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REV = "69aa12534a68223234cc4fd5bb182e5444206a75"
I, C = "04_月球数据/independence/", "04_月球数据/coarse/"
A = "01_基础知识/control_audit/"
P = "06_实验与结果/protocols/A11_holdout.json"
ALLOW = (P, I+"protocol.md", I+"split.json", I+"coverage.json", I+"exposure.json",
         I+"lola_tracks.csv", I+"lalt.csv", I+"crops.csv", A+"inputs.sha256",
         A+"stages.csv", A+"crosswalk.csv", A+"exposure_ranges.csv", C+"plan.json",
         C+"windows.csv", C+"correction.json", C+"verification.json",
         C+"a11_coarse.py", C+"coarse_io.py", C+"coarse_match.py")


def require(ok, name):
    if not ok:
        raise ValueError(name)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def metadata():
    docs = {}
    for key in ALLOW:
        docs[key] = subprocess.check_output(["git", "show", REV+":"+key], cwd=HERE)
    hashes = {k: digest(b) for k, b in docs.items()}
    parsed = {k: json.loads(v) for k, v in docs.items() if k.endswith(".json")}
    csvs = {k: list(csv.DictReader(StringIO(v.decode("utf-8-sig"))))
            for k, v in docs.items() if k.endswith(".csv")}
    archive = {row.split()[1]: row.split()[0] for row in docs[A+"inputs.sha256"].decode().splitlines()}
    for k in (P, I+"protocol.md", I+"split.json", I+"lola_tracks.csv"):
        require(archive[k.split("/")[-1]] == hashes[k], "control dependency "+k)
    policy = parsed[C+"plan.json"]["policy_sha256"]
    require(set(policy) == {P, I+"protocol.md", I+"split.json"} and
            all(hashes[k] == v for k, v in policy.items()), "policy dependency")
    require(parsed[I+"coverage.json"]["spec_sha256"] == hashes[I+"split.json"], "split dependency")
    versions = parsed[C+"verification.json"]
    for path, value in versions["sources"].items():
        if path.startswith(C):
            require(hashes[path] == value, path)
    require(versions["bundle_sha256"] == digest(json.dumps(versions["sources"], sort_keys=True).encode()),
            "bundle metadata")
    return parsed, csvs, hashes


def contained(rect, bounds):
    """Strict inner safety box, after all margins. A touch is not accepted."""
    x, X, y, Y = rect
    return bounds[0] < x <= X < bounds[1] and bounds[2] < y <= Y < bounds[3]


def policies(j):
    s = j[I+"split.json"]
    regions = {z["name"]: z for z in j[P]["regions"]}
    names = [("LM", "fit", "development"), ("north", "debug", "diagnostic"),
             ("LOLA-low-angle-south", "south_lola", "holdout"), ("LALT-20080307", "west_lalt", "holdout")]
    for name, k, expected in names:
        z = regions[name]
        x, X, y, Y = s[k]
        require(z["role"] == expected and z["lon"] == [x, X]
                and z["lat"][0] <= y < Y <= z["lat"][1], name)
    require(regions["west-buffer"]["role"] == "buffer" and
            regions["west-buffer"]["lon"] == s["quarantine_longitude"] ==
            [s["west_lalt"][1], s["fit"][0]], "buffer")
    require(not set(s["excluded_orbits"]) & set(s["locked_orbits"]), "overlapping orbits")
    require(s["planning_bounds_m"] == j[C+"plan.json"]["bounds_m"] == [-2100, -1700] and
            s["planning_height_m"] == j[C+"plan.json"]["start_m"] == -1900, "planning contract")
    require(s["image_halo_px"] == j[C+"plan.json"]["native_halo_px"] == 4, "halo")
    require(j[C+"correction.json"]["observed_minus_predicted_line_px"] ==
            {"M150361817LC": 0, "M150368601LC": 12, "M150361817RC": 0, "M150368601RC": 0}, "LC line")
    # Hypothetical geographic boxes only, no projection.
    require(not contained([23.375, 23.38, 1.4, 1.41], s["west_lalt"]), "global strip is not permission")
    require(not contained([23.38, 23.385, .45, .46], s["west_lalt"]), "touching buffer")
    require(not contained([23.389, 23.391, .65, .66], s["fit"]), "context crosses buffer")
    require(contained([23.4, 23.41, .65, .66], s["fit"]), "interior")
    return s


def orbit_class(s, orbit, minimum):
    if orbit in s["excluded_orbits"]:
        return "nac_excluded"
    if orbit in s["locked_orbits"]:
        return "south_lola"
    if minimum <= s["offnadir_limit_deg"]:
        return "quarantine"
    return "fit" if orbit % 2 == s["fit_parity"] else "debug"


def expand(rows):
    """Decode only product, orbit, record and spot identity bitsets, never a measurement."""
    keys = {field: set() for field in ("decoded", "coverage", "role_keys")}
    for r in rows:
        for field in keys:
            bits = int(r[field])
            require(0 <= bits < 32, "invalid bitset")
            for f in range(int(r["first"]), int(r["last"])+1):
                for spot in range(1, 6):
                    if bits & (1 << (spot-1)):
                        key = (r["product"], int(r["orbit"]), f, spot)
                        require(key not in keys[field], "duplicate identity")
                        keys[field].add(key)
    require(keys["role_keys"] | keys["coverage"] <= keys["decoded"], "identity not decoded")
    return keys


def south(c, s, j):
    tracks = {int(x["orbit"]): x for x in c[I+"lola_tracks.csv"]}
    stages = {int(x["orbit"]): x for x in c[A+"stages.csv"]}
    require(tracks.keys() == stages.keys() and len(tracks) == len(c[I+"lola_tracks.csv"]), "track index")
    keys = expand(c[A+"exposure_ranges.csv"])
    visits = c[A+"crosswalk.csv"]
    index = lambda t: (t["product"], int(t["orbit"]), int(t["record"]), int(t["spot"]))
    legacy = {index(t) for t in visits if t["old8"]}
    require(legacy == {index(t) for t in visits if t["old4"]} and
            legacy <= {index(t) for t in visits} <= keys["coverage"], "legacy identity")
    require(len(legacy) == j[I+"exposure.json"]["n_legacy_unique"], "legacy size")
    ids = keys["role_keys"]
    counts = {name: Counter(k[1] for k in rows) for name, rows in keys.items()}
    by_track = defaultdict(set)
    for k in ids:
        by_track[k[1]].add(k)
    locked = set(s["locked_orbits"])
    require(locked <= tracks.keys(), "missing locked orbit")
    audit = {}
    for orbit, t in tracks.items():
        require(orbit_class(s, orbit, float(t["min_angle_deg"])) == t["role"] == stages[orbit]["track"],
                "invalid role")
        for k, label in (("decoded", "raw_spots"), ("role_keys", "geo")):
            require(counts[k][orbit] == int(t[label]) == int(stages[orbit][k]), k)
        require(counts["coverage"][orbit] == int(stages[orbit]["coverage"]), "legacy coverage")
        if orbit not in locked:
            continue
        authorized = by_track[orbit]
        old = {k for k in legacy if k[1] == orbit}
        frame_ids = {k[:3] for k in authorized}
        old_frames = {k[:3] for k in old}
        require(len(authorized) == int(t["passed"]) and len(frame_ids) == int(t["frames"]), "south roster")
        require(int(t["ll"])+int(t["rr"]) == len(authorized), "south camera totals")
        audit[str(orbit)] = dict(spots=len(authorized), frames=len(frame_ids), LL=int(t["ll"]), RR=int(t["rr"]),
                                 in_old_coverage=len(authorized & keys["coverage"]),
                                 old_comparisons=len(old), old_frames=len(old_frames),
                                 shared_keys=len(authorized & old), shared_frames=len(frame_ids & old_frames))
    eligible = [int(o) for o, a in audit.items() if a["frames"] >= s["min_frames_per_south_orbit"]]
    remaining = sorted(o for o in eligible if not audit[str(o)]["old_comparisons"])
    require(sorted(eligible) == j[I+"coverage.json"]["lola_roles"]["south_lola"]["orbits"], "south subset")
    require(remaining == j[I+"exposure.json"]["other_orbits"], "remaining tracks")
    require(sum(v["spots"] for v in audit.values()) == j[I+"exposure.json"]["n_south"], "south total")
    require([int(o) for o, v in audit.items() if v["old_comparisons"]] ==
            j[I+"exposure.json"]["shared_orbits"], "orbit exposure")
    require(sum(v["shared_keys"] for v in audit.values()) == j[I+"exposure.json"]["identical_shots"],
            "shot exposure")
    return dict(decoded=len(keys["decoded"]), historical_candidates=len(keys["coverage"]),
                historic_comparisons=len(legacy), all_role_keys=len(ids), locked=audit,
                geometric_only=sorted(eligible), not_in_legacy_120=remaining,
                remaining_frames=sum(audit[str(o)]["frames"] for o in remaining),
                remaining_spots=sum(audit[str(o)]["spots"] for o in remaining),
                can_reach_min_orbits=len(remaining) >= s["min_south_orbits"])


def west(c, s, j):
    # Check pre-existing flags only. No use of measured diameters, heights or camera rays.
    rows = c[I+"lalt.csv"]
    first, last = s["lalt_table_rows_inclusive"]
    require([int(r["table_row"]) for r in rows] == list(range(first, last+1)), "frozen LALT rows")
    require(len(set(r["utc"] for r in rows)) == len(rows), "duplicate times")
    require(all(r["utc"].startswith("2008-03-07T12:08:") for r in rows), "pass identity")
    counts = {}
    for key in ("disc", "gauss", "primary", "stress100", "fwhm50"):
        for year, ix in (("11", slice(0, 2)), ("13", slice(2, 4))):
            flag = key+"_ok"+year
            for r in rows:
                require(int(r[flag]) == (r[key+"_geo"] == "1" and r[key+"_LC_bits"][ix] == "11"),
                        "support bit mismatch")
            counts[flag] = sum(int(r[flag]) for r in rows)
    require(counts == j[I+"coverage.json"]["lalt_coverage"], "west roster")
    windows = c[I+"crops.csv"]
    require(len(windows) == len({(r["table_row"], r["product"]) for r in windows}) == 4*len(rows),
            "old crop list")
    touches = Counter(r["product"] for r in windows
                      if int(r["first_sample"]) == 40 or int(r["stop_sample"]) == 5040)
    candidates = {r["table_row"] for r in rows if r["primary_ok11"] == "1"}
    flagged = [r for r in windows if r["product"] == "M150361817LC" and r["table_row"] in candidates
               and int(r["first_sample"]) == 40]
    require(all(r["support"] == "ok" for r in flagged), "old flag mismatch")
    return dict(planned=len(rows), passes=s["lalt_orbit_passes"], archived_flags=counts,
                old_crop_touches_science_edge=dict(touches), primary_touch_count=len(flagged),
                spare_preliminary_candidates=counts["primary_ok11"]-s["min_west_spots"],
                full_sweep_geometric_count=None, actual_valid_count=None)


def geometry(c, s, plan):
    # Reference lengths at planning radius. The fit proxy is a warning, not a west prediction.
    R = plan["ref_m"]+s["planning_height_m"]
    per_deg = R*math.pi/180
    w, e, lo, hi = s["west_lalt"]
    W = per_deg*(e-w)*math.cos(math.radians(lo))
    guard = s["guard_m"]["LALT"]+1
    pad = plan["padding_m"]
    rows = [r for r in c[C+"windows.csv"] if r["id"] == "L02" and r["pid"] == "M150368601LC"]
    require(len(rows) == 1, "development proxy")
    box = json.loads(rows[0]["box"])
    require(contained(box, s["fit"]), "fit proxy not interior")
    width = per_deg*(box[1]-box[0])*math.cos(math.radians(.655))
    span = s["planning_bounds_m"][1]-s["planning_bounds_m"][0]
    # Deliberately synthetic q, B, half-range examples. They do not come from the protected track.
    b = 20.
    fixed = b+2*pad+2*guard
    q = .55
    examples = {}
    for h in [200, 50]:
        examples[str(h)] = dict(
            forward_only_m=b+2*pad+2*q*h,
            forward_then_full_reverse_with_guard_m=fixed+q*(2*h+span),
            if_reverse_also_narrowed_m=fixed+q*4*h,
            admissible_center_interval_m=[s["planning_height_m"]-h+plan["fine_half_range_m"],
                                          s["planning_height_m"]+h-plan["fine_half_range_m"]])
    require(examples["50"]["if_reverse_also_narrowed_m"] < W <
            examples["50"]["forward_then_full_reverse_with_guard_m"], "counterexample")
    # Gap for an axis-aligned flat surface, before invalid masks or shear.
    require(plan["max_cell_m"] == 40, "cell spacing")
    return dict(R_m=R, width_at_south_m=W, width_at_north_m=per_deg*(e-w)*math.cos(math.radians(hi)),
                buffer_m=per_deg*(s["quarantine_longitude"][1]-e),
                fit_L02_second_LC_deg=box[1]-box[0], fit_L02_second_LC_m=width,
                fit_proxy_plus_guard_m=width+2*(s["guard_m"]["LALT"]-plan["fit_guard_m"]),
                synthetic_q=q, full_width_threshold_q=(W-fixed)/(2*span),
                example_by_half_search_m=examples, nominal_cell_spacing_m=plan["max_cell_m"],
                full_patch_center_span_m=63*.6, full_patch_gap_m=40-63*.6,
                if_margin12_span_m=39*.6, if_margin12_gap_m=40-39*.6)


def artificial_checks(s):
    # Only exact synthetic examples. No observed arrays or learned parameters.
    require(all(orbit_class(s, o, 16) == "nac_excluded" for o in (7293, 7294, 18569, 18570)),
            "NAC orbit denylist")
    require(orbit_class(s, 7293, 15) == "nac_excluded" and orbit_class(s, 10942, 15) == "south_lola"
            and orbit_class(s, 2000, 2) == "quarantine" and orbit_class(s, 2000, 2.1) == "fit"
            and orbit_class(s, 2001, 2.1) == "debug", "orbit precedence")
    # Three artificial nonempty tracks are not automatically three admissible tracks.
    frames = (10, 10, 2)
    require(len(frames) >= s["min_south_orbits"] >
            sum(n >= s["min_frames_per_south_orbit"] for n in frames), "count-only false pass")
    # Synthetic weights only: track A frames (0,0,0), (4); track B one frame (0).
    moment_a, moment_b = (0+4**2)/2, 0.
    pooled = math.sqrt((moment_a+moment_b)/2)
    require(pooled == 2 and pooled != math.sqrt(16/5) and pooled != math.sqrt(moment_a)/2, "weights")
    # Unit check at a fictional -1.000 km from a 1737.4 km sphere. No source records.
    require(-1.0*1000 == (1736400000-1737400000)/1000, "vertical datum")
    return dict(synthetic_hierarchical_rms=pooled, synthetic_spot_rms=math.sqrt(16/5),
                synthetic_mean_track_rms=math.sqrt(moment_a)/2,
                synthetic_track_frame_counts=frames, synthetic_eligible_tracks=2)


def run():
    j, c, hashes = metadata()
    s = policies(j)
    result = dict(revision=REV, input_sha256=hashes, west=west(c, s, j), south=south(c, s, j),
                  geometry=geometry(c, s, j[C+"plan.json"]), artificial=artificial_checks(s))
    require(not result["south"]["can_reach_min_orbits"] and
            result["west"]["actual_valid_count"] is None, "invalid inference")
    return json.dumps(result, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = run()
    if args.check:
        require(out == (HERE/"audit.json").read_text("utf8").strip(), "metadata snapshot changed")
        print("R009 archived metadata and synthetic checks passed")
    else:
        print(out)
