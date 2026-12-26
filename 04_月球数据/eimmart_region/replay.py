"""E020 horizontal-only replay. No acquisition or site search."""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.with_name("next_region")
CACHE = Path(r"E:\毕业设计\lunar-gs\local\worktrees\01\04_月球数据\next_region\raw")
PIDS = ["M1098408548RC", "M1098422839RC"]
BASE = "6a8bc27342845f3c6efb8768e7f986051b2384ad"
sys.path.insert(0, str(SOURCE))
import screen
from screen import K, dist, need
import tracks
import scenes
import gds
import decide
import verify


def read(name, folder=SOURCE):
    with (folder / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def disk(s):
    return set(s["all_query_orbits"] + s["camera_orbits"] + list(s["related_orbits"].values()))


def isolate(site, jackson, corners, box):
    hist = json.loads((SOURCE / "exclusion.json").read_text("utf8"))
    old = set(hist["orbit_exclusions"]) | disk(jackson)
    obs = set(hist["observations_both_sides"]) | set(jackson["observations"])
    x, y = site["xy"]
    w, e, s, n = box
    corner_km = lambda a, b: K * (abs(x-a) + abs(y-b))
    radius = math.ceil(50 + max(corner_km(*p) for p in corners))
    need(radius == site["km"] == 76 and max(corner_km(a,b) for a in (w,e) for b in (s,n)) < radius,
         "isolation radius")
    centers = hist["centers_east_north"] + [jackson["xy"]]
    radii = hist["legacy_disk_km"] + [jackson["km"]]
    minimum = min(dist(x, y, *p) for p in centers)
    gap = min(dist(x, y, *p)*K-radius-r for p, r in zip(centers,radii,strict=True))
    need(minimum-radius/K > 8 and gap > 0 and not (disk(site) & old)
         and not (obs & set(site["observations"])) and not site["unresolved"]
         and not jackson["unresolved"], "history conflict")
    return dict(trial="E020", source_commit=BASE, centers_east_north=centers+[site["xy"]],
                legacy_disk_km=radii+[radius], center_buffer_deg=8,
                orbit_exclusions=sorted(old | disk(site)),
                observations_both_sides=sorted(obs | set(site["observations"])),
                new_orbits=sorted(disk(site)), new_observations=site["observations"],
                overlaps_previous_orbits=[], overlaps_previous_observations=[],
                internal_related_query=site["overlap_related_query"],
                min_old_center_deg=minimum, min_gap_km=gap,
                monthly_series_control_unknown=True, rdr_authorized=False)


def check_tables(tables, orbits):
    centers, spots, edges = tables
    wins = {w["window"]: w["orbit"] for w in centers}
    ids = {p["local_id"]: p["window"] for p in spots}
    frames = {p["clock_key"].rsplit("/",1)[0] for p in spots}
    need(len(wins) == len(centers) == 364 and len(ids) == len(spots)
         and len(frames) == sum(w["frames"] for w in centers), "window/spot/frame reuse")
    sums = defaultdict(Fraction)
    for row in edges:
        a, b, w = [row[k] for k in ("a","b","window")]
        aa, bb = (tuple(map(int, k.split("/"))) for k in (a,b))
        same = aa[1] == bb[1]
        need(ids[a] == ids[b] == w and aa[0] == bb[0] == wins[w] and aa < bb
             and row["kind"] == ("same" if same else "cross")
             and 20 <= row["distance_m"] <= 100, "edge")
        sums[row["kind"], wins[w]] += Fraction(1, row["weight_denominator"])
    need(sums == {(k,o): Fraction(1,13) for k in ("same","cross") for o in orbits}, "weights")
    return len(frames)


def replay(create):
    log = json.loads((SOURCE / "audit.json").read_text("utf8"))
    jackson, site = log["checked"][:2]
    r, = [row for row in read("queue") if row["rank"] == "4"]
    r.update(x=float(r["x"]), y=float(r["y"]))
    need([r["image1"]+"RC", r["image2"]+"RC"] == PIDS and
         r["name"] == site["site"] == "EIMMARTA" and site["rank"] == 4 and
         site["xy"] == [r["x"],r["y"]] == [65.623708,24.1179] and
         log["selection"]["site"] == jackson["site"] == "JACKSONPK01" and
         r["exclude_observations"].split("|") == site["observations"], "identity")
    cams = [c for c in read("cameras") if c["rank"] == "4"]
    rr = [c for c in cams if c["frame"] == "RIGHT"]
    need([c["pid"] for c in rr] == PIDS and len(cams) == 4 and
         [int(c["orbit"]) for c in rr] == site["camera_orbits"] and
         all((p["width"],p["lines"],p["summing"],p["bits"],p["quality"],p["version"])
             == ("5064","52224","1","16","0","v1.9") for p in rr), "cameras")
    coords = lambda c: [(float(c[k+"_E"]),float(c[k+"_N"])) for k in scenes.CORNERS]
    typed = [{k: float(v) if k.endswith(("_E","_N")) else v for k,v in p.items()} for p in cams]
    bands = {s*2: scenes.band(r,s*2,[p for p in typed if p["pid"].endswith(s+"C")]) for s in "LR"}
    box = gds.bounds(bands)
    band = bands["RR"]
    info = {k:v for k,v in band.items() if k != "inner"}
    need(box == site["west_east_south_north"] and band["guaranteed_xy_km"][0] >= 1
         and band["guaranteed_xy_km"][1] >= 5, "box or band")
    protection = isolate(site,jackson,[p for c in cams for p in coords(c)],box)
    hashes = {}
    for name in ("lro_v68.nrb","points4.xy"):
        entry, = [i for i in read("requests") if i["name"] == name and i["saved_sha256"]]
        path = CACHE / name
        need(path.resolve() == path and path.is_file(), name)
        hashes[name] = sha256(path.read_bytes()).hexdigest()
        need(hashes[name] == entry["saved_sha256"], "digest "+name)
    with (CACHE/"points4.xy").open("rb") as f:
        need(f.readline().rstrip() == gds.COLUMNS, "horizontal fields")
    tracks.RAW = CACHE
    groups = tracks.passes(4,box)
    need(sorted(groups) == site["all_query_orbits"] and sum(map(len,groups.values())) == site["count"]
         and sorted(set(site["related_orbits"].values()) & set(groups)) ==
         site["overlap_related_query"] == [7601], "query")
    rows, pool = tracks.qualify(r,groups,band,site["camera_orbits"])
    rows = [dict(rank=4,side="RR",**v) for v in rows]
    need([{k:str(v) for k,v in row.items()} for row in rows] ==
         [t for t in read("tracks") if t["rank"]=="4" and t["side"]=="RR"], "track mismatch")
    info["eligible"] = sorted(pool)
    need(len(pool) == 13 and info["eligible"] == site["sides"]["RR"]["eligible"], "13 tracks")
    data, ws = decide.test_side(r,band,pool,info)
    need(json.loads(json.dumps(info)) == site["sides"]["RR"] and
         list(info["chosen"]) == list(site["sides"]["RR"]["chosen"]), "decision mismatch")
    tables = verify.export(data,ws)
    count = check_tables(tables, sorted(pool))
    selection = dict(site=site["site"],rank=4,side="RR",mode=info["decision"],orbits=sorted(pool),
                     N=len(pool),windows=len(ws),frames=count,spots=len(tables[1]),
                     same=sum(v.merit[3] for v in ws),cross=sum(v.merit[5] for v in ws),
                     **verify.az_verify(r,band,ws,data))
    audit = dict(authorized_rdr=False,selection=selection,checked=[site],sha256=hashes,
                 weight_per_orbit_per_kind="1/13", source_commit=BASE,
                 note="LL records inherited for the original box only; E020 uses RR only.")
    screen.HERE = HERE
    for name, table in zip(("centers","spots","edges","cameras","tracks"),(*tables,rr,rows),strict=True):
        with (SOURCE/(name+".csv")).open(encoding="utf8") as f:
            need(next(csv.reader(f)) == list(table[0]), "schema "+name)
        screen.save(name+".csv",table,create)
    screen.save("audit.json",audit,create)
    screen.save("exclusion.json",protection,create)
    print(selection, "gap_km",protection["min_gap_km"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    replay(p.parse_args().create)
