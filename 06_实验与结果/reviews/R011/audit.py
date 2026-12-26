"""Independent E005 geometry review. Stdout only, no image files or shot records."""
import argparse
from collections import Counter
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from rays import Camera, Site, WEST, SOUTH, ensure, extent, kernels, physical, within

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORD = "5cb77bf1bd82b858c86e991058622c58395fe816"
RUN = "f88f694c1fb9974d8dbdc949425f7197cae58423"
PREVIOUS = "5241ab3038dac4f212d40c03605e82f145e54107"
REC = "06_实验与结果/records/E005/"
PROT = "06_实验与结果/protocols/"
DATA = "04_月球数据/"
LEGACY = "06_实验与结果/reviews/R009/audit.json"
WEST_KEY, SOUTH_KEY = "west_lalt", "south_lola"
KEYS = ("west", "east", "south", "north")
PREFIX = ["M150361817", "M150368601"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def blob(rev, file):
    return subprocess.check_output(["git", "show", rev+":"+file], cwd=ROOT)


def table(data):
    return list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))


def load(local):
    manifest = json.loads(blob(RECORD, REC+"manifest.json"))
    ensure(manifest["revision"] == RUN and not manifest["dirty_inputs"] and manifest["rows"] == 634, "run id")
    files = {p: blob(RUN, p) for p in manifest["inputs"]}
    ensure({p: sha(b) for p, b in files.items()} == manifest["inputs"], "pinned sources")
    protocol = blob(RUN, PROT+"E005_实施.md")
    cfg = json.loads(files[PROT+"E005.json"])
    split = json.loads(files[DATA+"independence/split.json"])
    plan = json.loads(files[DATA+"coarse/plan.json"])
    shifts = json.loads(files[DATA+"coarse/correction.json"])["observed_minus_predicted_line_px"]
    ensure(cfg["order"] == [WEST_KEY, SOUTH_KEY] and cfg["side_m"] == 20 and cfg["extra_m"] == 0
           and split["guard_m"] == {"LALT": 50, "LOLA": 10}
           and tuple(split[WEST_KEY]) == WEST and tuple(split[SOUTH_KEY]) == SOUTH
           and plan["padding_m"] == 32 and plan["scene_prefix"] == PREFIX and plan["ref_m"] == 1737400
           and plan["bounds_m"] == split["planning_bounds_m"] == [-2100, -1700]
           and plan["start_m"] == split["planning_height_m"] == -1900
           and plan["native_halo_px"] == split["image_halo_px"] == 4, "geometry contract")
    ensure(shifts == {p+s: (12 if p == PREFIX[1] and s == "LC" else 0) for p in PREFIX for s in ["LC", "RC"]},
           "shift contract")
    prior = json.loads(blob(PREVIOUS, LEGACY))
    out = local/"04_训练输出/E005"
    raw = {f: blob(RECORD, REC+f) for f in ("trials.csv", "summary.json")}
    ensure({p: sha(b) for p, b in raw.items()} == manifest["outputs"], "frozen outputs")
    for name, data in raw.items():
        ensure(data == (out/name).read_bytes(), "local record "+name)
    summary = json.loads(raw["summary.json"])
    jobs = {}
    for role in cfg["order"]:
        payload = (out/(role+".json")).read_bytes()
        ensure(sha(payload) == summary["jobs"][role], "job digest")
        job = json.loads(payload)
        ensure(job["role"] == role and job["bundle_sha256"] == cfg["coarse_sha256"], "job identity")
        jobs[role] = job["blocks"]
        ensure(len(set(map(tuple, jobs[role]))) == len(jobs[role]), "duplicated blocks")
    # Location-only roster. No RDR/IMG/TAB access, even for rejected cases.
    roles = (local/"lalt/roles.csv").read_bytes()
    ensure(sha(roles) == "62304e7e6f5ece68505a4edbbdd9f2119af04f0ef2bdbca1f157a43ebb2541e4", "roles file")
    ids = sorted((r["role"], int(r["orbit"]), int(r["record"]), int(r["spot"]), r["pair"])
                 for r in table(roles))
    ensure(len(ids) == len({k[1:4] for k in ids}) == prior["south"]["all_role_keys"], "duplicate shots")
    ensure(sha(json.dumps(ids, separators=(",", ":")).encode()) == cfg["roles_digest"], "roles digest")
    west = table(files[DATA+"independence/lalt.csv"])
    ensure([int(r["table_row"]) for r in west] == list(range(39732, 39749)), "west roster")
    sites = [Site(float(r["lon_e"]), float(r["lat_n"])) for r in west]
    desired = [(WEST_KEY, 20080307, int(r["table_row"]), 0, "LC", int(r["primary_ok11"])) for r in west]
    desired += [(*t[:4], {"LL": "LC", "RR": "RC"}[t[4]], 1) for t in ids if t[0] == SOUTH_KEY]
    previous = prior["south"]["locked"]
    exposed = sorted(int(o) for o, a in previous.items() if a["old_comparisons"])
    ensure(exposed == cfg["former_exposure"] == [10942], "exposure")
    rows = table(raw["trials.csv"])
    ensure(len(rows) == len(desired) == 634, "count")
    for row, expected in zip(rows, desired, strict=True):
        role, orbit, record, spot, side, mask = expected
        ensure((row["role"], int(row["orbit"]), int(row["record"]), int(row["spot"]),
                row["camera"], int(row["prior"])) == expected, row["case"])
        ensure(row["case"] == f"{role}_{orbit}_{record}_{spot}" and
               int(row["exposed"]) == int(orbit in exposed), "identity or exposure")
        for i in ("0", "1"):
            view = row["view"+i]
            fields = [row[k+i] for k in (*KEYS, "width_m")]
            if view in ("ok", "window_split"):
                box = np.array(fields[:4], float)
                ensure(within(box, WEST if role == WEST_KEY else SOUTH) == (view == "ok"), "archive box")
            else:
                ensure(view in ("", "science_frame") and not any(fields), "inconsistent view status")
        if not row["view0"]:
            ensure(not row["view1"] and row["geometry"] == "block_split", "missing geometry")
        else:
            status = next((f"view{i}_"+row[f"view{i}"] for i in (0, 1) if row[f"view{i}"] != "ok"), "ok")
            ensure(status == row["geometry"], "view precedence")
        ensure(row["status"] == (row["geometry"] if mask else "prior_footprint"), "prior precedence")
    south = rows[len(west):]
    eligible = [r for r in south if r["status"] == "ok"]
    ensure(not jobs[WEST_KEY] and len(eligible) == len(jobs[SOUTH_KEY]), "export count")
    for r, (side, lon, lat, length, extra) in zip(eligible, jobs[SOUTH_KEY], strict=True):
        ensure(side == r["camera"] and length == 20 and extra == 0, "job metadata")
        sites.append(Site(lon, lat))
    ensure(set(cfg["south_counts"]) == set(previous) == set(map(str, split["locked_orbits"])), "locks")
    stats = {}
    for orbit, before in previous.items():
        part = [r for r in south if r["orbit"] == orbit]
        current = tally(part)
        ensure([len(part), current["frames_input"]] == [before["spots"], before["frames"]] ==
               cfg["south_counts"][orbit], "prior counts")
        ensure(sum(r["camera"] == "LC" for r in part) == before["LL"], "side")
        compare_counts(current, summary["orbits"][orbit])
        stats[orbit] = current
    ws, ss = tally(rows[:17]), tally(south)
    compare_counts(ws, summary["west"])
    compare_counts(ss, summary["south"])
    available = sorted(int(o) for o, t in stats.items() if t["frames"] >= split["min_frames_per_south_orbit"])
    after = sorted(set(available)-set(exposed))
    ensure(available == summary["enough_frames"] and after == summary["unexposed_here"] and
           summary["west_minimum"] == (ws["eligible"] >= split["min_west_spots"]) and
           summary["south_minimum"] == (len(available) >= split["min_south_orbits"]) and
           summary["south_after_audit"] == (len(after) >= split["min_south_orbits"]), "gates")
    clean = [r for r in south if not int(r["exposed"])]
    ledger = dict(west=ws, south=ss, orbits=stats, enough=available, after_audit=after,
                  south_without_10942=tally(clean), in_export_by_side=dict(Counter(r["camera"] for r in eligible)),
                  south_rejected_no_coordinate_replay=len(south)-len(eligible),
                  checked_keys=len(rows), roles_sha256=sha(roles), archived_jobs_sha256=summary["jobs"],
                  protocol_sha256=sha(protocol), manifest_inputs_checked=len(files), outputs=manifest["outputs"])
    return ledger, sites, rows[:17]+eligible, table(files[DATA+"orbit/scenes.csv"]), table(files[DATA+"orbit/kernels.csv"])


def tally(rows):
    counts = Counter(r["status"] for r in rows)
    frames = {(r["orbit"], r["record"]) for r in rows}
    kept = Counter((r["orbit"], r["record"]) for r in rows if r["status"] == "ok")
    return dict(n=len(rows), prior=sum(int(r["prior"]) for r in rows), eligible=counts.pop("ok", 0),
                frames=len(kept), frames_input=len(frames), retained_spots_per_frame=dict(Counter(kept.values())),
                failures=dict(counts), geometry=dict(Counter(r["geometry"] for r in rows)))


def compare_counts(ours, theirs):
    ensure(all(ours[k] == v for k, v in theirs.items()), "summary count mismatch")


def replay(site, row, cams):
    west = row["role"] == WEST_KEY
    region, guard = (WEST, 50.) if west else (SOUTH, 10.)
    nodes = site.nodes(42.)
    if not within(extent(nodes, guard), region):
        ensure(row["geometry"] == "block_split" and within(extent(site.up, guard), region), "domain rejection")
        return 0., 0.
    max_width_delta, max_box_delta = 0., 0.
    for i, prefix in enumerate(PREFIX):
        cam = cams[prefix+row["camera"]]
        state, box, _ = cam.rectangle(cam.project(nodes), guard, region)
        ensure(state == row["view"+str(i)], f"view {i} {row['case']}: {state}")
        if box is not None:
            reported = np.array([float(row[k+str(i)]) for k in KEYS])
            max_box_delta = max(max_box_delta, np.max(abs(box-reported))*site.scale)
            max_width_delta = max(max_width_delta, abs(float(row["width_m"+str(i)])-site.width(box)))
    ensure(max(max_width_delta, max_box_delta) < .001, f"box error {row['case']}: {max_box_delta}")
    return max_box_delta, max_width_delta


def bounds(rows):
    cols = ("strip_m", "nominal_ray_m", "endpoint_union_m", "point_plus_policy_m",
            "all_coarse_centers_m", "discrete_lower_m", "discrete_guarded_lower_m",
            "block_nodes_m", "padded_nodes_m", "native_rectangle_m", "e005_rectangle_m",
            "ray_agreement_m")
    result = {}
    for key in cols:
        a = np.array([r[key] for r in rows])
        result[key] = [a.min(), a.max()]
    for x, y in [("endpoint_union", "strip"), ("block_nodes", "strip"),
                 ("discrete_guarded_lower", "strip"), ("native_rectangle", "padded_nodes"),
                 ("e005_rectangle", "native_rectangle")]:
        a = np.array([r[x+"_m"]-r[y+"_m"] for r in rows])
        result[x+"_minus_"+y+"_m"] = [a.min(), a.max()]
    result.update(n=len(rows), n_ideal_centers_in_band=sum(r["geographic_point_fit"] for r in rows),
                  n_ideal_squares_in_band=sum(r["geographic_block_fit"] for r in rows),
                  upper_bound_with_guard=sum(int(r["discrete_guarded_lower_m"] < r["strip_m"]) for r in rows),
                  max_center_vs_endpoints_m=max(abs(r["all_coarse_centers_m"]-r["endpoint_union_m"]) for r in rows))
    return result


def run(local):
    ledger, sites, selected, scenes, inventory = load(local)
    sys.path.insert(0, str(local/"pkg/Lib/site-packages"))
    import spiceypy as sp
    ensure(Path(sp.__file__).resolve().is_relative_to(local/"pkg"), "unregistered SPICE")
    trace, differences = {}, []
    with kernels(sp, local/"orbit", inventory) as names:
        cams = {r["PRODUCT_ID"]: Camera(sp, r, 12 if r["PRODUCT_ID"] == "M150368601LC" else 0)
                for r in scenes if r["ORBIT_NUMBER"] in ("7293", "7294")}
        ensure(len(cams) == 4, "camera roster")
        for site, row in zip(sites, selected, strict=True):
            differences.append(replay(site, row, cams))
            if row["role"] == WEST_KEY:
                trace[row["record"]] = physical(cams["M150368601LC"], site, int(row["prior"]))
        periods = {name: cam.dt for name, cam in cams.items()}
    all17 = bounds(list(trace.values()))
    prior9 = bounds([r for r in trace.values() if r["prior"]])
    ensure(all17["n"] == 17 and prior9["n"] == 9 and all17["upper_bound_with_guard"] == 0, "upper bound")
    ensure(all17["max_center_vs_endpoints_m"] < .001, "coarse endpoint check")
    return dict(records=RECORD, implementation=RUN, previous=PREVIOUS, ledger=ledger, kernels=names,
                spiceypy=sp.__version__, cspice=sp.tkvrsn("TOOLKIT"), line_period_s=periods,
                replayed_sites=len(sites), replay_max_box_and_width_delta_m=np.max(differences, axis=0),
                second_LC_all=all17, second_LC_prior=prior9, second_LC_by_table_row=trace)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = json.dumps(run(args.local.resolve()), default=lambda x: x.tolist(), allow_nan=False,
                        sort_keys=True, indent=2)
    if args.check:
        ensure(json.loads(result) == json.loads((HERE/"results.json").read_bytes()), "R011 snapshot drift")
        print("R011 inventory, geometry and endpoint bounds verified")
    else:
        print(result)
