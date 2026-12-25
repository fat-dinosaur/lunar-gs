"""R014. Read only pinned public tables, never image or altimetry payloads."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import subprocess
from types import MappingProxyType

REV = "45e058774dd7ccc71765f082dc9406ebfd0a0eeb"
HERE = Path(__file__).resolve().parent
PUBLIC = {
    "06_实验与结果/protocols/E007_开发约定.md": "32687d448977d60cb4177c16493c5267adfcb92bcccad00c5eca46846ca959a4",
    "04_月球数据/lalt_orbit/track_windows.csv": "f16b15aecea0ec26d6bba1ae89506db544d64200007f96ea3db3ed733292ae1f",
    "04_月球数据/coarse/v1/windows.csv": "ddf68096f1c2b89688ef78983daa99618ab31c6c096d888c856b9e864d841868",
    "06_实验与结果/records/E005/README.md": "5f59842eed1d771cefbec02e15897d808bd788bf53f55ea2e25c8bd93d8b4bee",
    "04_月球数据/lalt_images/products.json": "f9766835882be721589f2f26bea21e0db41b7f22efdd0a80a3740526ba98f91e",
    "04_月球数据/lalt_sites/passages.csv": "98aa81c21f80e99fb246a78dc08c61fea4bb97a1f6f5abe6a65ba81af0ec39ec",
    "04_月球数据/lalt_sites/window.csv": "7f1cd4ccb6ce635c4bb84cffa94f90e778cc775f7c0d11df003a963ea5df34ec",
    "06_实验与结果/records/E005/manifest.json": "0a36e52a39085320f05ff702753cbb1a4495bcdb3e24c73b2567fca266bdbe52",
    "06_实验与结果/records/E005/summary.json": "800cd6ac9deb0e4ce1e1e754711ae1ffa5f4b72c6f091ee7447c19c05f525240",
    "06_实验与结果/records/E005/trials.csv": "bc5107aa3ba26db15f51e8c373b1cacb826cc5cef51c23ebff7cb248ec068e66",
    "06_实验与结果/protocols/E005.json": "fc41a60fdca1e112b54e3be87533799e708f79340eaeafc03e765d9b54545a80",
    "06_实验与结果/protocols/E005_实施.md": "70ac50cab609f153b2bc9197b52fe338efc4869d7431cf745c0b9eea000f37fa",
    "06_实验与结果/protocols/A11_holdout.json": "8fcd42c9a64593e5cadb9e60367faf368f298ed757692df9c8374a265ad581af",
    "04_月球数据/independence/split.json": "6536488a380a42539fa5c674975544696bd5789ee37ee7313a6904e9b01e9999",
    "04_月球数据/independence/protocol.md": "38104beea815026c5763e84696a2244e1f0c555cc9334328f0fa4e602d26f2d3",
    "04_月球数据/independence/coverage.json": "d91313ab5ada87fda3165e577e9ae353acf3e96f74641f84280bc761722ca524",
    "04_月球数据/independence/exposure.json": "286067a735da64033d8f0892325690667f63267360c20984c3d9f23ba1032a75",
    "04_月球数据/independence/lalt.csv": "155a6b40e8536243d12eabf23cfc9ddf0d887ea12da6205f0fd73709617f0ed7",
    "04_月球数据/independence/lola_tracks.csv": "d6524cb392a1fe6cea87269545e28d6a2c3cce18be890ccbadfe22e117a4a981",
    "04_月球数据/independence/留出审计.md": "2976e5b7f79de2841a178a06a22ad1620a6df8be4da94fb440da1d74fc11f641",
    "04_月球数据/altimetry/manifest.csv": "33d802e25eb346805c421a04d165c2f5a3dc9ad0214bff67430827cf78e9f504",
    "04_月球数据/coarse/correction.json": "0d4ea8d9b15c5b4a0a83c108e3e9696825f95599b048cefb118f225a510655ed",
    "04_月球数据/coarse/line_diagnostic.csv": "db30c8064b6f0e4952cc6058bb0f62fbcd2c5f57e53c1bf2d01595b97943cb4c",
    "04_月球数据/coarse/windows.csv": "79c9bd3948fbda1f1d067b27167c94f8c060f371bf15b6c99346bbe4ac2be736",
    "04_月球数据/coarse/plan.json": "401ea84b507be481e5b17d8d6c3cd0cd41fe9c421e3008decbd5e3a40e8d8922",
    "01_基础知识/control_audit/crosswalk.csv": "004d36f71c0489ba7eea452159f04c9abd9c0a84113f4d09b0a23924027f967a",
    "01_基础知识/control_audit/exposure_ranges.csv": "3de68b3aa2cec4f7770f01f20088dc53b0134b2ae54af59265bc1825c53caa90",
    "01_基础知识/control_audit/stages.csv": "d5fdb0522af654c3649ac3d5229283d606f247354a4ef12b64443e9eabd92c63",
}
WEST, SOUTH = "west_lalt", "south_lola"
# Only predicates on committed public metadata. No positive data-read capability.
BASE = frozenset({"inventory", "count"})
AUX = frozenset({"public_index", "fixed_geometry", "frozen_fit_row_offset"})


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sources(root=None):
    data = {}
    for path, digest in PUBLIC.items():
        if root is None:
            raw = subprocess.check_output(["git", "show", REV+":"+path], cwd=HERE)
        else:
            file = root / path
            require(file.resolve() == root.resolve() / path, "unexpected redirection")
            raw = file.read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == digest, "changed input "+path)
        name = "v1_windows.csv" if path.endswith("v1/windows.csv") else Path(path).name
        if name.endswith(".json"):
            data[name] = json.loads(raw)
        elif name.endswith(".csv"):
            data[name] = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    return data


@dataclass(frozen=True, slots=True)
class Entry:
    identity: str  # mission/product/version/orbit_or_day/record/spot
    group: str
    case: str
    camera: str
    prior: str
    geometry: str
    status: str
    exposure: str


def operations(item):
    if item.case:
        return BASE | {"archive_geometry", "history_count"}
    if item.group == "fit":
        return BASE | {"fit_candidate_count"}
    if item.group == "debug":
        return BASE | {"debug_candidate_count"}
    return BASE


class Gate:
    """Only accepts strict subsets of the canonical order. No caller-defined roles."""
    def __init__(self, items):
        seq = tuple(items)
        self.by_id = MappingProxyType({k.identity: (i, k) for i, k in enumerate(seq)})
        self.cases = MappingProxyType({k.case: k for k in seq if k.case})
        require(len(seq) == len(self.by_id) and len(self.cases) == sum(bool(k.case) for k in seq),
                "duplicated identity")

    def allows(self, batch, op, *, task="E005", inputs=("public_index",), complete=False):
        """One Boolean for the whole batch. A True verdict is scoped to op, never to any file."""
        if (type(task) is not str or task != "E005" or type(op) is not str
                or type(batch) not in (tuple, list) or not batch
                or type(inputs) is not tuple or not inputs or not all(type(s) is str for s in inputs)
                or len(set(inputs)) != len(inputs) or "public_index" not in inputs
                or type(complete) is not bool):
            return False
        if not set(inputs) <= (AUX if op == "archive_geometry" else {"public_index"}):
            return False
        prev = -1
        for entry in batch:
            if type(entry) is not Entry or any(type(getattr(entry, f)) is not str for f in Entry.__slots__):
                return False
            pos, trusted = self.by_id.get(entry.identity, (-1, None))
            if pos <= prev or entry != trusted or op not in operations(trusted):
                return False
            prev = pos
        return not complete or tuple(batch) == tuple(self.cases.values())


def key(row):
    return tuple(int(row[x]) for x in ("orbit", "record", "spot"))


def frames(keys):
    return {k[:2] for k in keys}


def multiplicity(keys):
    return dict(sorted(Counter(Counter(k[:2] for k in keys).values()).items()))


def roles(d):
    """Reconstruct the public range masks without raw records or a private role table."""
    spec = d["split.json"]
    products = {int(r["orbit"]): r for r in d["manifest.csv"]}
    tracks = {int(r["orbit"]): r for r in d["lola_tracks.csv"]}
    require(len(products) == len(d["manifest.csv"]) == len({p["stem"].split("/")[-1]
            for p in products.values()}) == 60, "product collisions")
    require(len(tracks) == len(d["lola_tracks.csv"]) == 21, "track collisions")
    for o, t in tracks.items():
        role = ("nac_excluded" if o in spec["excluded_orbits"] else SOUTH if o in spec["locked_orbits"]
                else "quarantine" if float(t["min_angle_deg"]) <= spec["offnadir_limit_deg"]
                else "fit" if o % 2 == spec["fit_parity"] else "debug")
        require(t["role"] == role and t["version"] == products[o]["version"], "role/version")

    raw, old_pool, indexed, records = set(), set(), set(), set()
    for r in d["exposure_ranges.csv"]:
        o, first, last = (int(r[k]) for k in ("orbit", "first", "last"))
        p = products[o]
        start = int(p["first_record"])
        require(r["product"] == p["stem"].split("/")[-1] and o in tracks and
                start <= first <= last < start+int(p["records"]), "RDR identity or range")
        masks = [int(r[k]) for k in ("decoded", "coverage", "role_keys")]
        require(0 < masks[0] < 32 and all(0 <= m <= 31 and not m & ~masks[0] for m in masks[1:]),
                "spot mask")
        for rec in range(first, last+1):
            require((o, rec) not in records, "overlapping frame ranges")
            records.add((o, rec))
            for mask, bucket in zip(masks, (raw, old_pool, indexed), strict=True):
                bucket.update((o, rec, i+1) for i in range(5) if mask & (1 << i))
    visible, a, legacy = set(), set(), set()
    for r in d["crosswalk.csv"]:
        k = key(r)
        o = k[0]
        expected = tracks[o]["role"] if k in indexed else "outside"
        require(k not in visible and k in old_pool and r["product"] == products[o]["stem"].split("/")[-1]
                and r["track_role"] == tracks[o]["role"] and r["point_role"] == expected
                and bool(r["old4"]) == bool(r["old8"]), "legacy key")
        visible.add(k)
        if r["old_a"] == "1":
            a.add(k)
        if r["old8"]:
            legacy.add(k)
    sets = [raw, old_pool, indexed, visible, a, legacy]
    require([len(x) for x in sets] == [38825, 2574, 3121, 135, 109, 120], "history totals")
    stages = {int(s["orbit"]): s for s in d["stages.csv"]}
    require(set(stages) == set(tracks) and len(stages) == len(d["stages.csv"]), "stage tracks")
    for o, t in tracks.items():
        s = stages[o]
        part, pool, ids, v, comp, used = [{k for k in group if k[0] == o} for group in sets]
        expected = (len(part), len(pool), len(ids), len(ids & pool), len(v), len(comp), len(used),
                    len(frames(used)), len(used & ids), len(frames(used) & frames(ids)))
        names = "decoded coverage role_keys exposure_in_role centers a_compare legacy120 legacy_frames same_role_key same_role_frame"
        require(expected == tuple(int(s[x]) for x in names.split()) and s["track"] == t["role"]
                and len(part) == int(t["raw_spots"]) and len(ids) == int(t["geo"]), "stage counts")
    return products, tracks, sets


def fit_offset(d):
    corr, plan = d["correction.json"], d["plan.json"]
    fixed = corr["observed_minus_predicted_line_px"]
    require(corr["line_diagnostic_sha256"] == PUBLIC["04_月球数据/coarse/line_diagnostic.csv"], "calibration source")
    w, e, s, n = d["split.json"]["fit"]
    result = {}
    for block, side in (("L03", "LC"), ("R03", "RC")):
        group = [r for r in d["line_diagnostic.csv"] if r["id"] == block]
        pids = [x+side for x in plan["scene_prefix"]]
        require(len(group) == 4 and len(d["line_diagnostic.csv"]) == 8, "fit source")
        for name in ("v1_windows.csv", "windows.csv"):
            windows = [r for r in d[name] if r["id"] == block]
            require([r["pid"] for r in windows] == pids, "wrong camera")
            for win in windows:
                x, y, z, t = json.loads(win["box"])
                require(w < x <= y < e and s < z <= t < n, "support leaves fit")
        shift = round(median(float(r["line_offset_px"]) for r in group))
        require([fixed[p] for p in pids] == [0, shift], "line correction")
        result[block] = shift
    require(result == {"L03": 12, "R03": 0} and len(fixed) == 4, "registration")
    return result


def site_index(d):
    """Read only published counts, row ranges and product identities. No E007 prediction job."""
    pair = d["products.json"]
    require([p["id"] for p in pair] == ["M1115627847LC", "M1115656261LC"]
            and len({p["image_sha256"] for p in pair}) == 2, "different image pair")
    candidates = [r for r in d["passages.csv"] if r["rank"] == "1"]
    windows = [r for r in d["window.csv"] if r["rank"] == "1"]
    days = ["20080312", "20080629", "20080326"]
    require([r["day"] for r in candidates] == [w["date"] for w in windows] == days, "dates or order")
    totals, by_rank = {}, []
    for r, w in zip(candidates, windows, strict=True):
        a, b, n, m = [int(t[x]) for t in (r, w) for x in ("first_row", "last_row")]
        require(r["runs"] == "1" and int(r["selected"]) == int(r["seen"]) == b-a+1
                and a <= n <= m <= b and m-n+1 == int(w["number"]), "candidate arc")
        totals[r["day"]] = [b-a+1, m-n+1]
        by_rank.extend((r["day"], nrow) for nrow in range(a, b+1))
    rows = d["track_windows.csv"]
    ordered = [(x["date"], int(x["row"])) for x in rows]
    require(len(set(ordered)) == len(ordered) == 154 and ordered == by_rank,
            "day/row identity, order or coverage changed")
    require(all(x["utc"][:10].replace("-", "") == x["date"] for x in rows), "date mismatch")
    mismatches = sum(k != v for k, v in zip(by_rank, sorted(ordered), strict=True))
    require(list(totals.values()) == [[53, 15], [53, 14], [48, 13]], "denominators")
    return dict(by_day_full_window=totals, retained_denominator=sum(x[0] for x in totals.values()),
                actual_order_mismatches=0, mismatches_if_one_side_sorted=mismatches,
                order_sha256=sha256(json.dumps(ordered, separators=(",", ":")).encode()).hexdigest(),
                diagnostic_window=sum(x[1] for x in totals.values()), image_ids=[p["id"] for p in pair])


def build(d):
    spec, cfg, manifest = d["split.json"], d["E005.json"], d["manifest.json"]
    summary, exposure, coverage = d["summary.json"], d["exposure.json"], d["coverage.json"]
    require(manifest["id"] == cfg["id"] == "E005" and manifest["rows"] == 634 and
            not manifest["dirty_inputs"] and summary["stage"] == "geometry" and not summary["independent"],
            "unexpected protocol")
    require(coverage["lola_ids_sha256"] == cfg["roles_digest"], "private digest references differ")
    for path, digest in PUBLIC.items():
        if path in manifest["inputs"]:
            require(digest == manifest["inputs"][path], "input drift")
        if path.startswith("06_实验与结果/records/E005/") and path.endswith(("summary.json", "trials.csv")):
            require(digest == manifest["outputs"][Path(path).name], "output drift")
    products, tracks, sets = roles(d)
    raw, pool, indexed, visible, control, legacy = sets
    south = {k for k in indexed if tracks[k[0]]["role"] == SOUTH}
    touched = {o for o, _, _ in legacy} & set(spec["locked_orbits"])
    require(sorted(touched) == exposure["shared_orbits"] == cfg["former_exposure"] == [10942]
            and not (legacy & south) and len(south) == exposure["n_south"], "whole-orbit exposure")
    require({int(x) for x in cfg["south_counts"]} == set(spec["locked_orbits"]), "locked set")
    west = d["lalt.csv"]
    first, last = spec["lalt_table_rows_inclusive"]
    require([int(w["table_row"]) for w in west] == list(range(first, last+1)), "LALT roster")
    expected = [(WEST, (20080307, int(w["table_row"]), 0), "LC", w["primary_ok11"]) for w in west]
    for o, rec, spot in sorted(south):
        t = tracks[o]
        ll, rr, total = (int(t[k]) for k in ("ll", "rr", "geo"))
        require(ll+rr == total == int(t["passed"]) and min(ll, rr) == 0, "unknown camera binding")
        expected.append((SOUTH, (o, rec, spot), "LC" if ll else "RC", "1"))
    entries = []
    ok = set()
    reasons = {WEST: Counter(), SOUTH: Counter()}
    require(len(expected) == len(d["trials.csv"]) == manifest["rows"], "case count")
    for row, (role, k, cam, prior) in zip(d["trials.csv"], expected, strict=True):
        o, rec, spot = k
        case = f"{role}_{o}_{rec}_{spot}"
        require(key(row) == k and row["case"] == case and row["camera"] == cam and row["role"] == role
                and row["exposed"] == str(int(o in touched)) and row["prior"] == prior, "case identity")
        views = row["view0"], row["view1"]
        if views == ("", ""):
            geometry = "block_split"
        else:
            require(all(v in {"ok", "science_frame", "window_split"} for v in views), "missing view")
            geometry = next((f"view{i}_{v}" for i, v in enumerate(views) if v != "ok"), "ok")
        status = "prior_footprint" if prior == "0" else geometry
        require(row["status"] == status and row["geometry"] == geometry, "status or precedence")
        if status == "ok":
            require(role == SOUTH, "unexpected west pass")
            ok.add(k)
        else:
            reasons[role][status] += 1
        if role == WEST:
            family, exp = "SELENE-LALT/LALT_LGT_TS_20080307/V2.0", "one_pass_prior_visibility"
        else:
            family = "LRO-LOLA/"+products[o]["stem"].split("/")[-1]+"/"+products[o]["version"]
            exp = "legacy_whole_orbit" if o in touched else "conditional_prior_visibility"
        ident = f"{family}/{o}/{rec}/{spot}"
        entries.append(Entry(ident, role, case, cam, prior, geometry, status, exp))
    for tag, role in (("west", WEST), ("south", SOUTH)):
        require(dict(reasons[role]) == summary[tag]["failures"] and
                summary[tag]["prior"] == sum(e.group == role and e.prior == "1" for e in entries),
                "summary failures")

    # Membership outside E005 is just a public bookkeeping predicate, never approval to open data.
    for k in sorted(raw-south):
        o, rec, spot = k
        group = tracks[o]["role"]
        if group == SOUTH:
            group = "locked_outside"
        elif group != "nac_excluded" and k not in indexed:
            group = "outside"
        ident = f"LRO-LOLA/{products[o]['stem'].split('/')[-1]}/{products[o]['version']}/{o}/{rec}/{spot}"
        exp = "legacy_whole_orbit" if o in touched else "decoded"
        entries.append(Entry(ident, group, "", "", "", "", "index_only", exp))
    gate = Gate(entries)
    require(gate.allows(tuple(gate.cases.values()), "archive_geometry", complete=True), "incomplete ledger")
    report = {}
    for o in spec["locked_orbits"]:
        ids, kept, old, covered, used_a = [{k for k in group if k[0] == o}
                                            for group in (south, ok, legacy, pool, control)]
        rejected = ids-kept
        mixed = frames(kept) & frames(rejected)
        counts = [len(ids), len(frames(ids))]
        archive = summary["orbits"][str(o)]
        require(counts == cfg["south_counts"][str(o)] and
                [len(ids), len(kept), len(frames(kept))] == [archive[k] for k in ("n", "eligible", "frames")],
                "orbit denominator")
        report[o] = dict(input_points_frames=counts, pass_points_frames=[len(kept), len(frames(kept))],
                         initial_spots_per_frame=multiplicity(ids), pass_spots_per_frame=multiplicity(kept),
                         mixed_records=sorted(rec for _, rec in mixed),
                         pass_in_mixed=sum(k[:2] in mixed for k in kept),
                         reject_in_mixed=sum(k[:2] in mixed for k in rejected),
                         old_coverage_keys=len(covered), old_comparisons_to_A=len(used_a),
                         old_A_and_stereo=len(old & used_a), old_coverage_and_current=len(covered & ids),
                         legacy_points_frames=[len(old), len(frames(old))], legacy_shared_points=len(old & ids),
                         legacy_shared_frames=len(frames(old) & frames(ids)), orbit_exposed=o in touched)
    enough = {o for o, row in report.items() if row["pass_points_frames"][1] >= spec["min_frames_per_south_orbit"]}
    require(sorted(enough) == summary["enough_frames"] and sorted(enough-touched) == summary["unexposed_here"]
            and len(enough) < spec["min_south_orbits"] and
            not any(summary[f] for f in ("west_minimum", "south_minimum", "south_after_audit")), "group gates")
    cases = tuple(gate.cases.values())
    checks = ("inventory", "archive_geometry", "history_count", "fit_candidate_count", "debug_candidate_count",
              "read_image", "read_height", "predict", "register", "train", "tune", "score", "cache", "export")
    totals = {op: sum(gate.allows([entry], op) for entry in cases) for op in checks}
    blocked = sum(k[0] in touched for k in ok)
    return gate, dict(public_revision=REV, e007_public_metadata=site_index(d), pinned_files=len(PUBLIC), e005_cases=len(cases),
                      by_group=Counter(e.group for e in entries), allowed_e005_by_operation=totals,
                      history=dict(decoded=len(raw), old_pool=len(pool), role_keys=len(indexed),
                                   old_centers=len(visible), old_A=len(control), old_stereo=len(legacy),
                                   old_stereo_frames=len(frames(legacy)), old_A_and_stereo=len(control & legacy)),
                      registration_line_px=fit_offset(d), west_prior=sum(int(r["primary_ok11"]) for r in west),
                      failures=reasons, locked=report, total_south=dict(input_points_frames=[len(south), len(frames(south))],
                      pass_points_frames=[len(ok), len(frames(ok))], passed_but_exposed=blocked,
                      passed_conditional_only=len(ok)-blocked, rejected=len(south-ok),
                      mixed_frames=len(frames(ok) & frames(south-ok)), allowed_new_data_reads=sum(
                          gate.allows([x], op) for x in cases if x.group == SOUTH
                          for op in ("read_height", "read_image"))))


def main():
    p = ArgumentParser()
    p.add_argument("--root", type=Path, help="use exact public files from a local checkout instead of pinned Git blobs")
    p.add_argument("--check", action="store_true")
    p.add_argument("--case", help="exact E005 case identifier")
    p.add_argument("--op")
    args = p.parse_args()
    if args.op is not None and args.case is None:
        p.error("--op requires --case")
    if args.op is None:
        args.op = "inventory"
    gate, report = build(sources(args.root))
    result = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if args.check:
        require(json.loads(result) == json.loads((HERE/"results.json").read_bytes()), "snapshot drift")
        print("R014: public ledger, historical masks, registration and policy verified")
    if args.case is not None:
        found = gate.cases.get(args.case)
        allowed = gate.allows([found], args.op)
        output = dict(operation=args.op, allowed=allowed)
        if allowed:
            output.update(identity=found.identity, group=found.group, exposure=found.exposure, status=found.status)
        print(json.dumps(output, sort_keys=True))
        if not allowed:
            raise SystemExit(3)
    elif not args.check:
        print(result)


if __name__ == "__main__":
    main()
