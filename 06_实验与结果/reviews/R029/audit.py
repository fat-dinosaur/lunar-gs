"""R029. Independent CT01 eligibility only. Python 3.12 stdlib, no target imports, no height scores."""
import ast
from bisect import bisect_left
from collections import Counter
import csv
from datetime import datetime
from decimal import Decimal as D, localcontext
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REVISION = "4749b01a01bbe936d9997024d75639ccebfd9192"
BASE = "06_实验与结果/"
RELEASE = BASE+"replication/E007_release/"
PRED = BASE+"replication/E007_predictions/"
LOCK = BASE+"protocols/E007_sources.json"
GEO = "04_月球数据/lalt_orbit/track_windows.csv"
CORE = "01_基础知识/"
TR = CORE+"track_robustness/track_sensitivity.py"
CT = [CORE+"cross_track/"+n+".py" for n in ("geometry", "score")]
SCORE = ["05_算法代码/external/"+n+".py" for n in ("score_track", "compare_track")]
DAYS = [("20080312", 47475, 53), ("20080629", 70366, 53), ("20080326", 16923, 48)]
INDEX = PRED+"prediction.json"
RECEIPTS = [PRED+f"{i:03}.json" for i in range(1, 155)]
ALLOWED = {GEO, LOCK, TR, *CT, *SCORE, INDEX, *RECEIPTS, BASE+"protocols/E007_实施.md",
           BASE+"protocols/E007.json", RELEASE+"observations.json", RELEASE+"first_summary.json",
           RELEASE+"release.json"}
H, TOL = D(6), D("0.9")
PI = D("3.14159265358979323846264338327950288419716939937510")
FIELDS = ("schema", "gap", "affine_key")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def show(path):
    require(path in ALLOWED, "out of scope")
    return subprocess.check_output(["git", "show", REVISION+":"+path], cwd=HERE)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def canonical(obj):
    return digest((json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode())


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def load(b):
    return json.loads(b, object_pairs_hook=unique)


def literals(raw):
    tree = ast.parse(raw)
    pins, result = None, {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_PINS"
                                                for t in node.targets):
            pins = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name == "sensitivity":
            ret = node.body[-1]
            require(isinstance(ret, ast.Return) and isinstance(ret.value, ast.Call)
                    and isinstance(ret.value.func, ast.Name) and ret.value.func.id == "dict",
                    "unexpected TR01 result contract")
            result = {v.arg: ast.literal_eval(v.value) for v in ret.value.keywords if v.arg in FIELDS}
    require(pins and set(result) == set(FIELDS), "TR01 literal extraction")
    return pins, result


def read_inputs():
    raw = {p: show(p) for p in sorted(ALLOWED-set(RECEIPTS))}
    sha = {p: digest(v) for p, v in raw.items()}
    lock = load(raw[LOCK])
    freeze = lock["prediction"] | lock["scoring"]
    for p in (GEO, TR, *CT, *SCORE, BASE+"protocols/E007.json", BASE+"protocols/E007_实施.md"):
        require(sha[p] == freeze[p], p+" seal")
    pins, labels = literals(raw[TR])
    for p in CT:
        require(pins[p.removeprefix(CORE)] == digest(raw[p].replace(b"\r\n", b"\n")), p+" pin")
    first = load(raw[RELEASE+"first_summary.json"])["uncertainty"]
    cfg = load(raw[BASE+"protocols/E007.json"])
    require(cfg["order"] == [list(t) for t in DAYS] and cfg["nominal_diameter_m"] == 40
            and cfg["radius_m"] == 1737400 and cfg["contrast"] == "MAE(inverse)-MAE(gs)", "study")
    pub = load(raw[RELEASE+"release.json"])
    for key, path in (("summary", RELEASE+"first_summary.json"), ("predictions", INDEX),
                      ("freeze", LOCK), ("reference", RELEASE+"observations.json")):
        require(pub[key+"_sha256"] == sha[path], key+" digest")
    require(pub["id"] == "E007" and pub["n"] == len(RECEIPTS), "release")
    observations = load(raw[RELEASE+"observations.json"])["records"]
    entries = load(raw[INDEX])["records"]
    positions = list(csv.DictReader(io.StringIO(raw[GEO].decode("utf-8"))))
    groups = {day: [] for day, _, _ in DAYS}
    roster = [(day, start+i) for day, start, n in DAYS for i in range(n)]
    records = zip(roster, entries, positions, observations, RECEIPTS, strict=True)
    for j, ((day, row), entry, pos, obs, path) in enumerate(records, start=1):
        address = {k: pos[k] for k in ("date", "row", "utc", "lat_N", "lon_E")}
        b = entry["binding"]
        require((day, row) == (pos["date"], int(pos["row"])) == (obs["day"], obs["row"])
                and b["position"] == address and b["sequence"] == j and b["height_unit"] == "m"
                and b["reference_radius_m"] == 1737400, "address")
        blob = show(path)
        packet = load(blob)
        require(digest(blob) == entry["receipt_sha256"] and packet["key"] == f"{j:03}"
                and canonical(b) == packet["signature"], "receipt")
        utc = datetime.fromisoformat(pos["utc"])
        require(utc.strftime("%Y%m%d") == day, "UTC")
        bad = []
        if datetime(2008, 3, 12, 1, 29, 52) <= utc <= datetime(2008, 3, 12, 3, 0, 8):
            bad.append("quarantine")
        if obs["height_m"] is None:
            bad.append("no_ref")
        else:
            require(type(obs["height_m"]) is int, "expected radial integer m")
        r = packet["result"]
        require(entry["status"] == r["status"], "status")
        if r["status"] != "ok":
            require(r["estimands"] == {}, "failure with output")
            bad.append(r["status"])
        else:
            available = []
            for method in ("gs", "inverse"):
                est = r["estimands"]["common"][method]
                v = est["d40_m"]
                require(v is None or (type(v) in (int, float) and math.isfinite(v)), "nonfinite")
                require((v is not None) == est["nominal40"] == (est["clearance_m"] > 30), "nominal")
                available.append(v is not None)
            require(available[0] == available[1], "unpaired methods")
            if not available[0]:
                bad.append("no_D40")
        # Do not retain numerical heights or individual predicted readings.
        groups[day].append(dict(row=row, lat=D(pos["lat_N"]), utc=utc, bad="+".join(bad)))
    return groups, sha, labels, first


def nearest(x, target):
    """Ascending coordinates. Earlier (southern) index wins exact distance ties."""
    k = bisect_left(x, target)
    if k == 0:
        return 0
    if k == len(x):
        return k-1
    return k-1 if target-x[k-1] <= x[k]-target else k


def design(s):
    require(all(b > a for a, b in zip(s, s[1:])), "repeated northing")
    for j, center in enumerate(s):
        pair = []
        for direction in (-1, 1):
            target = center+direction*H
            k = nearest(s, target)
            if abs(s[k]-target) <= TOL:
                pair.append((k, "ok"))
            else:
                pair.append((None, "outside" if target < s[0] or target > s[-1] else "gap"))
        yield j, pair[0], pair[1]


def check_double(s, j, pair):
    """Separate all-candidates calculation on binary64 northing, also check membership."""
    for direction, chosen in zip((-1, 1), pair, strict=True):
        k = min(range(len(s)), key=lambda i: abs(s[i]-s[j]-6*direction))
        ok = abs(abs(s[k]-s[j])-6) <= .9
        require((k if ok else None) == chosen, "northing representation changed key")


def gate(total, kept, width):
    require(0 <= kept <= total, "support")
    clauses = {"count": kept >= 8, "fraction": 4*kept >= 3*total,
               "span": width is not None and width >= 12}
    return max(8, (3*total+3)//4), clauses


def limits(values):
    return [float(min(values)), float(max(values))] if values else None


def analyse(day, original):
    ordered = sorted(original, key=lambda r: r["lat"])
    rows = [r["row"] for r in ordered]
    times = [r["utc"] for r in ordered]
    north = [(r["lat"]-ordered[0]["lat"])*D("1737.4")*PI/180 for r in ordered]
    lat0 = math.radians(float(original[0]["lat"]))
    floats = [1737.4*(math.radians(float(r["lat"]))-lat0) for r in ordered]
    geometry, kept, ledger = [], [], []
    half, selected_half, elapsed = [], [], Counter()
    use_counts, lost_counts, losses = Counter(), Counter(), Counter()
    holes = [i for i in range(len(ordered)-1) if abs((times[i+1]-times[i]).total_seconds()) > 1.1]
    decisions, tie_gaps = [], []
    for j, (u, uflag), (v, vflag) in design(north):
        check_double(floats, j, (u, v))
        for direction in (-1, 1):
            offsets = sorted(abs(y-north[j]-direction*H) for y in north)
            decisions.append(abs(offsets[0]-TOL))
            tie_gaps.append(offsets[1]-offsets[0])
        record = dict(day=day, center_row=rows[j], center_from_south_km=f"{north[j]:.9f}",
                      south_row=rows[u] if u is not None else "", north_row=rows[v] if v is not None else "",
                      south_match=uflag, north_match=vflag, south_km="", north_km="",
                      center_bad=ordered[j]["bad"], south_bad="", north_bad="",
                      crosses_time_gap="", triple_status="no_geometry")
        ledger.append(record)
        if u is None or v is None:
            continue
        a, b = north[j]-north[u], north[v]-north[j]
        require(u < j < v and abs(a-H) <= TOL and abs(b-H) <= TOL, "wrong triple")
        require(abs((b*north[u]+a*north[v])/(a+b)-north[j]) < D("1e-34"), "weight sign")
        half.extend((a, b))
        elapsed.update([abs((times[i]-times[j]).total_seconds()) for i in (u, v)])
        geometry.append(j)
        triple = (u, j, v)
        bad = [i for i in triple if ordered[i]["bad"]]
        if bad:
            lost_counts.update(rows[i] for i in bad)
            losses["+".join(k for k, i in zip(("S", "C", "N"), triple) if i in bad)] += 1
        else:
            kept.append(j)
            selected_half.extend((a, b))
            use_counts.update(rows[i] for i in triple)
        record.update(south_km=f"{a:.9f}", north_km=f"{b:.9f}", south_bad=ordered[u]["bad"],
                      north_bad=ordered[v]["bad"], crosses_time_gap=int(any(u <= z < v for z in holes)),
                      triple_status="lost" if bad else "supported")
    n, total = len(kept), len(geometry)
    width = north[kept[-1]]-north[kept[0]] if kept else None
    needed, tests = gate(total, n, width)
    require(not all(tests.values()) and total > 0, "unexpected eligible pass; no score computed")
    expected = dict(n=n, total=total, status="missing", reason="insufficient_CT01_support")
    missing = Counter(r["bad"] for r in ordered if r["bad"])
    details = dict(n_positions=len(rows), ascending_row_order=rows[0] < rows[-1],
                   north_width_km=float(north[-1]), missing_points=missing, nominal=len(rows)-sum(missing.values()),
                   unsupported_geometry=Counter(t["south_match"]+"/"+t["north_match"] for t in ledger
                                                if t["triple_status"] == "no_geometry"),
                   geometric=total, supported=n, ratio=n/total, required=needed, deficit=max(0, needed-n),
                   max_lost=total-needed, criteria=tests, span_center_km=float(width) if width else 0.,
                   center_rows_south_north=[rows[kept[0]], rows[kept[-1]]],
                   geometric_halfspan_km=limits(half), supported_halfspan_km=limits(selected_half),
                   supported_fullspan_km=limits([D(t["south_km"])+D(t["north_km"]) for t in ledger
                                                if t["triple_status"] == "supported"]),
                   time_offsets_s={str(k): v for k, v in elapsed.items()},
                   gap_crossings={s: sum(t["crosses_time_gap"] for t in ledger if t["triple_status"] == s)
                                  for s in ("lost", "supported")},
                   unique_support_points=len(use_counts), max_reuse=max(use_counts.values()),
                   missing_point_incidences=lost_counts, lost_by_missing_role=losses,
                   min_gate_margin_km=float(min(decisions)), min_first_second_gap_km=float(min(tie_gaps)))
    return expected, details, ledger


def synthetic():
    def run(q, n, missing=()):
        p = [D(i)*D(q) for i in range(n)]
        geom = [(i, j, k) for j, (i, _), (k, _) in design(p) if i is not None and k is not None]
        kept = [j for i, j, k in geom if not set(missing).intersection((i, j, k))]
        width = p[kept[-1]]-p[kept[0]] if kept else None
        _, flags = gate(len(geom), len(kept), width)
        return [len(geom), len(kept), float(width) if width is not None else None, all(flags.values())]

    tests = {
        "sixteen": run("1.5", 16), "seventeen": run("1.5", 17),
        "central_missing": run("1.5", 17, (8,)), "large_spacing": run("2.5", 50),
        "two_adjacent_holes": run("1.5", 25, (11, 12)), "two_end_holes": run("1.5", 25, (0, 24)),
    }
    require(tests == {"sixteen": [8, 8, 10.5, False], "seventeen": [9, 9, 12., True],
                      "central_missing": [9, 6, 9., False], "large_spacing": [0, 0, None, False],
                      "two_adjacent_holes": [17, 11, 24., False], "two_end_holes": [17, 15, 21., True]},
            "constructed support checks")
    require(nearest([D("5.4"), D("6.6")], D(6)) == 0, "southern tie")
    require(all(side[1] == "ok" for side in list(design([D(0), D("5.1"), D(12)]))[1][1:]),
            "inclusive distances")
    require(all(gate(12, 9, D(12))[1].values()) and not all(gate(12, 8, D(12))[1].values()),
            "inclusive support")
    require(gate(43, 32, D(12))[0] == 33 and gate(35, 26, D(12))[0] == 27, "rounding")
    return tests


def main():
    tests = synthetic()
    groups, sha, labels, first = read_inputs()
    by_day, diagnostic, ledger = {}, {}, []
    for day, rows in groups.items():
        by_day[day], diagnostic[day], items = analyse(day, rows)
        ledger.extend(items)
    expected = dict(by_day=by_day, equal_pass=dict(n=sum(v["n"] for v in by_day.values()),
                    total=sum(v["total"] for v in by_day.values()), reason="incomplete_passes",
                    status="missing", missing_days=[d for d in by_day if by_day[d]["status"] == "missing"]))
    comparisons = first["comparisons"]
    require(set(first) == {*FIELDS, "comparisons"}, "unexpected uncertainty fields")
    require(set(comparisons) == {"inverse", "joint", "prior", "stereo"}, "control names")
    for method, outputs in comparisons.items():
        names = {"point", "edge"} | ({"chord_6km"} if method == "inverse" else set())
        require(set(outputs) == names, "method outputs")
    published = comparisons["inverse"]["chord_6km"]
    require(canonical(published) == canonical(expected) and expected == published, "chord keys or outcome")
    require(labels == {k: first[k] for k in FIELDS}, "TR01 string mismatch")
    require(labels == dict(schema="TR01", gap="control_minus_gs", affine_key="offset_m,half_drift_m"),
            "unexpected strings")
    require(len(ledger) == 154 and len({(t["day"], t["center_row"]) for t in ledger}) == 154, "ledger")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(ledger[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(ledger)
    csv_text = buf.getvalue()
    count = sum(len(q) for q in by_day.values())+len(expected["equal_pass"])-1+len(by_day)
    require(count == 19, "leaf count")
    report = dict(revision=REVISION, hashes=sha, receipts=len(RECEIPTS), center_csv_sha256=digest(csv_text.encode()),
                  support=diagnostic, synthetic=tests, reconstructed=expected, branch_leaf_count=count,
                  matched_source_literals=labels, string_leaf_count=len(labels))
    json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--centers"]:
        sys.stdout.write(csv_text)
    elif sys.argv[1:] == ["--verify"]:
        for filename, text in [("checks.json", json_text), ("centers.csv", csv_text)]:
            require((HERE/filename).read_bytes() == text.encode(), "changed "+filename)
        print("Verified 154 centers, 19 chord leaves and 3 source literals. No scores calculated.")
    elif not sys.argv[1:]:
        sys.stdout.write(json_text)
    else:
        raise SystemExit("expected no option, --verify or --centers")


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 44
        main()
