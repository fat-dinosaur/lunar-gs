"""TA01 post hoc ranking envelopes only. Only git-show public inputs."""
import argparse
from collections import defaultdict
from datetime import datetime
from fractions import Fraction as Q
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

from bounds import Rays, Square, average, describe, forms, outward, scalar

HERE = Path(__file__).resolve().parent
PIN = "4749b01a01bbe936d9997024d75639ccebfd9192"
BASE = "06_实验与结果/replication/E007_"
DAYS = ("20080312", "20080629", "20080326")
PAIR = ("inverse", "gs")
VERT = (1, 5, 20, 100)
XY = (1, 3, 5, 10)


def check(ok):
    if not ok:
        raise ValueError("TA01 public identity, coverage or calculation mismatch")


def blobs(names):
    cmd = ["git", "-C", str(HERE), "show", "--no-textconv"]
    raw = subprocess.check_output(cmd + [PIN+":"+BASE+n+".json" for n in names])
    docs = raw.split(b"\n}\n")
    check(len(docs) == len(names)+1 and docs[-1] == b"")
    return [item+b"\n}\n" for item in docs[:-1]]


def read():
    seal, manifest, obs, first = blobs(["release/release", "predictions/prediction",
                                        "release/observations", "release/first_summary"])
    seal = json.loads(seal)
    for k, obj in zip(("predictions", "reference", "summary"), (manifest, obs, first)):
        check(sha256(obj).hexdigest() == seal[k+"_sha256"])
    ledger = json.loads(manifest)["records"]
    refs = json.loads(obs, parse_float=Q)["records"]
    check(seal["id"] == "E007" and len(ledger) == len(refs) == seal["n"] == 154)
    docs = blobs([f"predictions/{i:03d}" for i in range(1, 155)])
    groups = defaultdict(list)
    for i, (entry, r, raw) in enumerate(zip(ledger, refs, docs, strict=True), 1):
        check(entry["receipt_sha256"] == sha256(raw).hexdigest())
        doc = json.loads(raw, parse_float=Q)
        b, result = entry["binding"], doc["result"]
        p = b["position"]
        check(doc["key"] == f"{i:03d}" and i == b["sequence"] and b["height_unit"] == "m"
              and (p["date"], int(p["row"])) == (r["day"], r["row"])
              and result["status"] == entry["status"]
              and bool(result["estimands"]) == (result["status"] == "ok"))
        groups[r["day"]].append((p, result["estimands"].get("common"), r))
    check(tuple(groups) == DAYS and list(map(len, groups.values())) == [53, 53, 48])
    return groups, json.loads(first)


def edge(a, b, verified):
    p, _, r = a
    q = b[0]
    check(int(p["row"])+1 == int(q["row"]))
    dt = (datetime.fromisoformat(q["utc"])-datetime.fromisoformat(p["utc"])).total_seconds()
    lat, lon, lat2, lon2 = [math.radians(float(z[k])) for z in (p, q) for k in ("lat_N", "lon_E")]
    h = math.sin((lat2-lat)/2)**2 + math.cos(lat)*math.cos(lat2)*math.sin((lon2-lon)/2)**2
    length = 2*1737400*math.asin(math.sqrt(h))
    state = r["status_next"]
    return (.9 <= dt <= 1.1 and 1350 <= length <= 1650
            and (state is True if verified else state is not False))


def dataset(group, guard, edges, verified=False):
    points = []
    for i, (p, methods, r) in enumerate(group):
        if (not methods or r["height_m"] is None or
                "2008-03-12T01:29:52" <= p["utc"] < "2008-03-12T03:00:08.001"):
            points.append(None)
            continue
        z = [methods[k] for k in PAIR]
        take = [q["d40_m"] is not None and (not guard or q["guard40"]) for q in z]
        check(take[0] == take[1])
        if not take[0]:
            points.append(None)
            continue
        pair = []
        for q in z:
            values = [q["d40_m"]]
            if guard:
                a = q["disks"][1]
                check(len(a) == 17 and abs(a[0]-values[0]) < Q(1, 10**8))
                values.extend(a[1:])
            pair.append(tuple(Q(h)-r["height_m"] for h in values))
        x = Q(2*i, len(group)-1)-1
        points.append((pair, (Q(1), x, 2*x*x-1)))
    if not edges:
        return [p for p in points if p is not None]
    diffs = []
    for i, (a, b) in enumerate(zip(points, points[1:])):
        if a is not None and b is not None and edge(group[i], group[i+1], verified):
            def minus(u, v):
                return tuple(x-y for x, y in zip(u, v, strict=True))
            diffs.append(([minus(v, u) for u, v in zip(a[0], b[0])], minus(b[1], a[1])))
    return diffs


def direct(tracks, j=0):
    return sum(sum(abs(p[0][j])-abs(p[1][j]) for p, _ in track)/len(track)
               for track in tracks)/len(tracks)


def verify_base(tracks, dates, first, guard, edges, candidates):
    kind = "difference" if edges else "point"
    if candidates:
        source = first["candidate_only"]["protected" if guard else "nominal"]
    else:
        source = first["protected"][kind] if guard else first[kind]
    check(source["n"] == dict(zip(dates, map(len, tracks))))
    for day, track in zip(dates, tracks):
        check(abs(float(direct([track]))-source["gain_by_pass"][day]["inverse"]) < 1e-10)
    check(abs(float(direct(tracks))-source["equal_pass_gain_m"]["inverse"]) < 1e-10)
    if not guard and not candidates:
        part = "edge" if edges else "point"
        tr = first["uncertainty"]["comparisons"]["inverse"][part]["equal_pass"]
        check(abs(float(direct(tracks))-tr["gap_m"]) < 1e-10)
    if guard and not candidates:
        p = first["sensitivity"]["pressure_"+("edge" if edges else "point")]["40"]
        check(all(abs(float(direct(tracks, j))-p["gain_m"]["inverse"][j]) < 1e-9
                  for j in range(17)))


def independent(fns):
    return lambda r: average(f(r) for f in fns)


def regional(tracks, guard):
    constant = list(forms(tracks, "constant"))
    cap = max(100, math.ceil(max(abs(c/a) if a else 0 for _, c, a, _ in constant)))
    values = VERT if cap == 100 else (*VERT, cap)
    whole = describe(scalar(constant, cap), values, True)
    if cap > 100:
        whole["bounds_m"].pop(str(cap))
    data = dict(zero_all=whole)
    if guard:
        for kind in ("gradient_mean", "gradient_each"):
            obj = Square(forms(tracks, kind), max(XY))
            data[kind+"_all"] = describe(obj.bounds, XY)
        fan = Rays(tracks)
        data["rays_all"] = describe(fan.bounds, (10, 50))
        data["rings_all_m"] = {str(r): outward(fan.ring(r)) for r in (10, 50)}
    return data


def pass_families(tracks, guard):
    per = [dict(n=len(t), base_m=float(direct([t]))) for t in tracks]
    overall = {}
    kinds = ["constant", "linear", "quadratic", "affine"]
    if guard:
        kinds.extend(["gradient_mean", "gradient_each", "rays"])
    for kind in kinds:
        if kind == "rays":
            limits = (10, 50)
            fans = [Rays([t]) for t in tracks]
            fns = [f.bounds for f in fans]
            for r in limits:
                overall.setdefault("rings_m", {})[str(r)] = outward(average(f.ring(r) for f in fans))
        elif kind in ("affine", "gradient_mean", "gradient_each"):
            limits = VERT if kind == "affine" else XY
            fns = [Square(forms([t], kind), max(limits)).bounds for t in tracks]
        else:
            limits = VERT
            fns = [scalar(forms([t], kind), max(limits)) for t in tracks]
        for t, fn, obj in zip(tracks, fns, per):
            check(fn(0) == (direct([t]),)*2)
            obj[kind] = describe(fn, limits)
        overall[kind] = describe(independent(fns), limits)
    return overall, per


def run():
    groups, first = read()
    table = {}
    for case, guard, edges, candidates in (
        ("point", False, False, False), ("guard_point", True, False, False),
        ("edge", False, True, False), ("guard_edge", True, True, False),
        ("candidate_edge", False, True, True), ("candidate_guard_edge", True, True, True)
    ):
        dates = DAYS[1:] if candidates else DAYS
        tracks = [dataset(groups[d], guard, edges) for d in dates]
        check(all(tracks))
        verify_base(tracks, dates, first, guard, edges, candidates)
        if guard and candidates:
            checked = [dataset(groups[d], True, True, True) for d in dates]
            check(checked == tracks)
            ref = first["candidate_only"]["protected_confirmed"]
            check(abs(float(direct(checked))-ref["equal_pass_gain_m"]["inverse"]) < 1e-10)
        separate, passes = pass_families(tracks, guard)
        shared = regional(tracks, guard)
        if edges:
            # Differencing cancels the intercept. The two feasible sets coincide.
            check(all(obj["linear"] == obj["affine"] for obj in [separate, *passes]))
        for name, obj in shared.items():
            if name == "rings_all_m":
                continue
            wider = separate["constant" if name == "zero_all" else name[:-4]]
            for radius, (a, b) in obj["bounds_m"].items():
                lo, hi = wider["bounds_m"][radius]
                check(lo <= a <= float(direct(tracks)) <= b <= hi)
        table[case] = dict(n=sum(map(len, tracks)), base_m=float(direct(tracks)),
                           by_day=dict(zip(dates, passes)), trackwise=separate,
                           shared=shared)
        print(case, table[case]["n"], flush=True)
    return dict(schema="TA01.post_hoc.1", commit=PIN, sign="inverse-gs",
                units="m except budget_mm", candidate_guard_confirmed_identical=True,
                confirmed_nominal_TR01=True, cases=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    result = run()
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n"
    path = HERE / "envelopes.json"
    if args.save:
        path.write_text(text, encoding="utf-8", newline="\n")
    else:
        check(path.read_text(encoding="utf-8") == text)
    print("TA01 post hoc bounds verified, seconds", round(perf_counter()-start, 3))
