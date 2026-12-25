"""No network. Verify only the six authorized committed geometry objects and preregistration."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
import io
import json
import math
import subprocess

if __package__:
    from .reference import HERE, PLAN, R, CENTER, PIDS, git, check
else:
    from reference import HERE, PLAN, R, CENTER, PIDS, git, check

SOURCE = "4d0dadbdf5dc45fcfbf87e7713f20e7bcdaffc65"
DIRECTORY = "04_月球数据/next_region/"
OBJECTS = {
    "README.md": "1748a9f8f0158ff08bbc5fc79c2a34f2565d34aa",
    "cameras.csv": "3a50b40b3a2a0d736edb01552e39703e89c41df0",
    "centers.csv": "9215692298611edec5eebcba6c9f57c6713bff23",
    "audit.json": "2eb7842322046111d70ae5eedcbd7866c233f2d7",
    "spots.csv": "7c9ab37b7ec6ce5a0f35de325ca479c7299f13b5",
    "edges.csv": "4c16e14c79caf11f8ce4842b5180338e3e39bffe",
    "exclusion.json": "a99e6e444a259f46b7031f170eea874290db0838",
    "plan.md": "6e57587e4c48de8572c1e31549ab7faa38a5fd11",
}


def read(name):
    sha = OBJECTS[name]
    check(git("rev-parse", SOURCE+":"+DIRECTORY+name).decode().strip() == sha, name)
    return git("cat-file", "blob", sha).decode("utf-8-sig")


def rows(name):
    return list(csv.DictReader(io.StringIO(read(name+".csv"))))


def separation(a, b):
    x, y, u, v = map(math.radians, (*a, *b))
    return R*.001*math.acos(min(1., math.sin(y)*math.sin(v)+math.cos(y)*math.cos(v)*math.cos(x-u)))


def point(r):
    return float(r["lon_e"]), float(r["lat_n"])


@lru_cache(maxsize=1)
def snapshot():
    git("merge-base", "--is-ancestor", PLAN["preregistration"], SOURCE)
    check(set(PLAN["handoff"]) == set(OBJECTS)-{"plan.md", "exclusion.json"}, "contract")
    read("plan.md")
    for name in ("plan.md", "exclusion.json"):
        check(git("rev-parse", PLAN["preregistration"]+":"+DIRECTORY+name).decode().strip() ==
              OBJECTS[name], "changed plan")
    old = json.loads(read("exclusion.json"))
    audit = json.loads(read("audit.json"))
    selection, site = audit["selection"], audit["checked"][0]
    summary = read("README.md")
    check(all(t in summary for t in (*PIDS, PLAN["candidate"], "436", "1,015", "3,148", "96 km")),
          "README identity")
    check(not audit["authorized_rdr"] and selection["site"] == site["site"] == PLAN["candidate"]
          and selection["side"] == "RR" and site["km"] == PLAN["exclusion_km"] == 96
          and site["xy"] == list(CENTER) and site["camera_orbits"] == PLAN["orbits"]
          and selection["mode"] == "all tracks" and not site["unresolved"], "candidate changed")
    cameras = [c for c in rows("cameras") if c["pid"] in PIDS]
    check([c["pid"] for c in cameras] == list(PIDS), "two ordered views")
    for c, orb in zip(cameras, PLAN["orbits"], strict=True):
        check(int(c["orbit"]) == orb and c["frame"] == "RIGHT" and c["pid"][:-2] in site["observations"]
              and all(c[k].startswith(PLAN["date"]+"T") for k in ("start", "stop"))
              and [c[k] for k in ("width", "lines", "flight", "summing", "quality", "version",
                                   "bits", "sample_type")] ==
              ["5064", "52224", "+X", "1", "0", "v1.9", "16", "LSB_INTEGER"], "camera mode")
    tracks = set(selection["orbits"])
    queries, related = set(site["all_query_orbits"]), set(site["related_orbits"].values())
    check(len(queries) == 29 and related == {2084, 2085, 37900, 37902} and len(site["observations"]) == 6
          and tracks == set(site["sides"]["RR"]["eligible"]) and tracks <= queries
          and not (tracks & (related | set(PLAN["orbits"])))
          and not ((queries | related | set(PLAN["orbits"])) & set(old["orbit_exclusions"]))
          and not (set(site["observations"]) & set(old["observations_both_sides"])), "identity conflict")
    for other in audit["checked"][1:]:
        check(not tracks.intersection(other.get("all_query_orbits", [])), "selected track reused")
    w, e, s, n = site["west_east_south_north"]
    extent = [(u, v) for u in (w, e) for v in (s, n)]
    for c in cameras:
        extent.extend((float(c[k+"_E"]), float(c[k+"_N"])) for k in
                      ("Upper left", "Upper right", "Lower left", "Lower right"))
    radius = max(separation(CENTER, p) for p in extent)
    for center, disk in zip(old["centers_east_north"], old["legacy_disk_km"], strict=True):
        d = separation(CENTER, center)
        check(d > disk+site["km"] and d-radius > R*.001*math.radians(old["center_buffer_deg"]),
              "old geographic protection")
    stations, spots, edges = rows("centers"), rows("spots"), rows("edges")
    by_id = {r["window"]: r for r in stations}
    check(len(by_id) == len(stations) == selection["windows"] == 436 and
          {int(r["orbit"]) for r in stations} == tracks, "site count")
    keys, frame_keys, by_site = {}, {}, defaultdict(list)
    for r in spots:
        win = r["window"]
        orbit, seq, slot = map(int, r["local_id"].split("/"))
        clock = tuple(map(int, r["clock_key"].split("/")))
        check(int(by_id[win]["orbit"]) == orbit == clock[0] and slot == clock[-1]
              and r["local_id"] not in keys and separation(CENTER, point(r)) < 96, "spot identity")
        keys[r["local_id"]] = (win, (orbit, seq))
        check(frame_keys.setdefault((orbit, seq), (clock[:-1], win)) == (clock[:-1], win), "frame")
        by_site[win].append(r["utc"])
    check(len({r["clock_key"] for r in spots}) == len(spots) == selection["spots"]
          and len({v[0] for v in frame_keys.values()}) == len(frame_keys), "duplicate identity")
    counts = dict(tracks=len(tracks), sites=len(stations), frames=len(frame_keys), spots=len(spots))
    check(counts == PLAN["counts"] and selection["N"] == len(tracks), "not 16/436/1015/3148")
    mass, amount = defaultdict(Fraction), Counter()
    for edge in edges:
        k, win = edge["kind"], edge["window"]
        a, b = keys[edge["a"]], keys[edge["b"]]
        check(a[0] == b[0] == win and k == ("same" if a[1] == b[1] else "cross"), "wrong endpoints")
        amount[win, k] += 1
        mass[a[1][0], k] += Fraction(1, int(edge["weight_denominator"]))
    check(len(mass) == 32 and set(mass.values()) == {Fraction(1, 16)}, "track weights")
    counts_by_site = Counter(v[1] for v in frame_keys.values())
    centers = []
    for r in stations:
        key = r["window"]
        check(counts_by_site[key] == int(r["frames"]) and separation(CENTER, point(r)) < 96
              and all(int(r[k]) == amount[key, k] for k in ("same", "cross")), "window mismatch")
        centers.append(dict(site=key, orbit=r["orbit"], utc_first=min(by_site[key]), utc_last=max(by_site[key]),
                            lon_e_deg=r["lon_e"], lat_n_deg=r["lat_n"]))
    body = "\n".join("|".join(r.values()) for r in centers).encode("ascii")
    detail = dict(commit=SOURCE, objects=OBJECTS, counts=counts, orbits=sorted(tracks),
                  same=selection["same"], cross=selection["cross"], query_orbits=len(queries),
                  ordered_centers_sha256=hashlib.sha256(body).hexdigest(),
                  max_camera_or_query_corner_km=radius, isolation="known lock only")
    return detail, centers, cameras


def locked():
    detail, centers, cameras = snapshot()
    check(json.loads((HERE/"lock.json").read_text(encoding="utf8")) == detail, "missing lock")
    return centers, cameras


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    if ap.parse_args().freeze:
        git("merge-base", "--is-ancestor", SOURCE, PLAN["branch"])
        with (HERE/"lock.json").open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(snapshot()[0], indent=2)+"\n")
    print(len(locked()[0]), PIDS, snapshot()[0]["counts"])
