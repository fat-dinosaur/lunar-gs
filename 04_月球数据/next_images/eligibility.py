"""Offline E014 custody gate over committed public geometry only."""
from collections import Counter
import csv
from fractions import Fraction
import io
from itertools import combinations
import json
import math
import subprocess
import sys

from sealed import HERE, ROOT, PIDS, ORBITS, check, encode, sha, archive

BRANCH = "refs/heads/topic/01-pilot"
PRE = "3f163ffe2484e6ceb4efbcf79497b0bfbfa31caf"
SNAP = "4d0dadbdf5dc45fcfbf87e7713f20e7bcdaffc65"
REGION = "04_月球数据/next_region/"
FILES = ("README.md", "cameras.csv", "centers.csv", "audit.json", "spots.csv", "edges.csv")
CODE = ("PLAN.md", "sealed.py", "eligibility.py", "acquire.py", "test_custody.py")
TRACKS = [876, 1216, 1911, 2432, 2954, 3475, 3997, 4518, 5388, 5561, 6431, 7474, 8169, 10079, 10254, 10949]
CENTER = [196.796934, 22.053589]
RADIUS = 96
EXPECTED = dict(tracks=16, windows=436, frames=1015, spots=3148, same=4202, cross=6547)


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", *args], cwd=ROOT)


def committed(name):
    data = git("cat-file", "blob", "HEAD:"+HERE.relative_to(ROOT).as_posix()+"/"+name)
    check(data == (HERE/name).read_bytes(), "uncommitted custody file "+name)
    return data


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def distance_deg(x, y):
    a, b, c, d = map(math.radians, (*x, *y))
    hav = math.sin((d-b)/2)**2+math.cos(b)*math.cos(d)*math.sin((c-a)/2)**2
    return math.degrees(2*math.asin(math.sqrt(hav)))


def inside(xy):
    return math.radians(distance_deg(xy, CENTER))*1737.4 < RADIUS


def candidate(audit, old):
    check(old["trial"] == "E014" and old["rdr_authorized"] is False
          and audit["authorized_rdr"] is False, "authorization")
    group = audit["checked"]
    check([g["rank"] for g in group] == list(range(3, 15)) and len(group) == old["max_sites"], "queue")
    wins, eight = [], []
    for g in group:
        check(not g["unresolved"], "unknown observation orbit")
        for side, result in g["sides"].items():
            n = len(result["eligible"])
            if n == 8:
                eight.append((g["rank"], g["site"], side))
            if result["decision"] == "all tracks":
                check(n > 8, "priority candidate")
                wins.append((g["rank"], side))
    check(eight == [(10, "SCHLUTER01", "RR")] and wins[0] == (3, "RR"), "wrong selection order")
    cap = group[7]["sides"]["RR"]["capacity"]
    check(cap["10175"]["max_north"] == 4 and cap["12548"]["max_north"] == 6
          and cap["12548"]["cross"] == 0, "eight-track failure")
    g, result = group[0], audit["selection"]
    check(g["site"] == result["site"] == "JACKSONPK01" and g["xy"] == CENTER and g["km"] == RADIUS
          and result["rank"] == 3 and result["side"] == "RR" and result["mode"] == "all tracks"
          and result["N"] == 16 and result["orbits"] == TRACKS == g["sides"]["RR"]["eligible"]
          and all(result[k] == EXPECTED[k] for k in ("windows", "spots", "same", "cross")), "selection")
    main = [p[:-2] for p in PIDS]
    obs = set(g["observations"])
    cam = set(g["camera_orbits"])
    related = set(g["related_orbits"].values())
    hits = set(g["all_query_orbits"])
    locked = cam | related | hits
    check(g["camera_orbits"] == list(ORBITS.values()) and g["observations"][:2] == main
          and len(obs) == 6 and obs == set(main) | set(g["related_orbits"])
          and related == {2084, 2085, 37900, 37902} and len(hits) == 29 and hits.issuperset(TRACKS)
          and not g["overlap_related_query"] and len(locked) == 35, "source identities")
    check(locked.isdisjoint(old["orbit_exclusions"]) and obs.isdisjoint(old["observations_both_sides"]),
          "prior identity conflict")
    shared = set()
    for other in group[1:]:
        other_tracks = set(other["all_query_orbits"]) | set(other["camera_orbits"]) | set(other["related_orbits"].values())
        check(obs.isdisjoint(other["observations"]) and other_tracks.isdisjoint(set(TRACKS) | cam | related),
              "batch identity conflict")
        shared |= hits & other_tracks
    separations = [distance_deg(CENTER, point)-math.degrees((km+RADIUS)/1737.4)
                   for point, km in zip(old["centers_east_north"], old["legacy_disk_km"], strict=True)]
    check(len(separations) == 5 and min(separations) > old["center_buffer_deg"] == 8, "old buffer conflict")
    w, e, s, n = g["west_east_south_north"]
    check(all(inside([lon, lat]) for lon in (w, e) for lat in (s, n)), "outside disk")
    return dict(site=g["site"], side="RR", center_east_north=CENTER, radius_km=RADIUS,
                checked=len(group), exact_eight_failed=eight, feasible_multi=wins, chosen_tracks=TRACKS,
                blocked_orbits=sorted(locked), blocked_observations_both_sides=sorted(obs),
                query_only_overlap_with_other_held_sites=sorted(shared),
                excluded_old_orbits=len(old["orbit_exclusions"]), excluded_old_obs=len(old["observations_both_sides"]),
                min_old_disk_gap_deg=round(min(separations), 6), prior_identity_conflicts=0,
                unknown_control_exposure=old["monthly_series_control_unknown"], rdr_authorized=False)


def cameras(data):
    chosen = {}
    for pid in PIDS:
        row, = [r for r in rows(data) if r["pid"] == pid]
        fixed = dict(rank="3", frame="RIGHT", orbit=str(ORBITS[pid]), summing="1", bits="16", quality="0",
                     sample_type="LSB_INTEGER", width="5064", lines="52224", version="v1.9", cdr=archive(pid, ".IMG"))
        check(all(row[k] == v for k, v in fixed.items()) and float(row["label_ms"]) == 0.9008
              and all(row[k].startswith("2013-01-15T") for k in ("start", "stop")), "camera "+pid)
        for key in ("Upper left", "Upper right", "Lower left", "Lower right"):
            check(inside([float(row[key+"_E"]), float(row[key+"_N"])]), "camera footprint")
        chosen[pid] = {k: row[k] for k in (*fixed, "start", "stop", "sclk", "label_ms")}
    return chosen


def geometry(centers, spots, edges, chosen):
    windows, frame_ids, frame_times, local, clocks = {}, {}, {}, {}, set()
    by_orbit = Counter()
    for row in centers:
        w = row["window"]
        orbit, first, nf = (int(row[k]) for k in ("orbit", "first_seq", "frames"))
        check(w == f"{orbit}-{first}-{nf}" and w not in windows and 1 <= nf <= 3 and orbit in TRACKS,
              "window identity")
        check(inside([float(row["lon_e"]), float(row["lat_n"])]), "window disk")
        windows[w] = row
        by_orbit[orbit] += 1
        for seq in range(first, first+nf):
            check((orbit, seq) not in frame_ids, "frame reuse")
            frame_ids[orbit, seq] = w
    check(by_orbit == {int(k): v for k, v in chosen.items()} == {o: 16 if o == 876 else 28 for o in TRACKS},
          "window count per track")
    for a, b in combinations(windows.values(), 2):
        dx, dy = (abs(float(a[k])-float(b[k])) for k in ("east_m", "north_m"))
        check(dy >= 180 or (a["orbit"] != b["orbit"] and dx >= 180), "center spacing")
    for s in spots:
        key, instant = s["local_id"], s["clock_key"]
        orbit, seq, slot = map(int, key.split("/"))
        o, met, tick, beam = map(int, instant.split("/"))
        frame = orbit, seq
        check(orbit == o and slot == beam and 1 <= slot <= 5 and 0 <= tick < 2**32
              and key not in local and instant not in clocks and frame_ids[frame] == s["window"], "spot identity")
        check(inside([float(s["lon_e"]), float(s["lat_n"])]), "spot disk")
        time = (met*2**32+tick, s["utc"])
        check(frame_times.setdefault(frame, time) == time, "inconsistent frame")
        clocks.add(instant)
        local[key] = frame
    check(frame_ids.keys() == frame_times.keys() and len(set(t[0] for t in frame_times.values())) == len(frame_times)
          and len(set(t[1] for t in frame_times.values())) == len(frame_times), "frame bijection")
    for (o, seq), w in frame_ids.items():
        if frame_ids.get((o, seq+1)) == w:
            dt = (frame_times[o, seq+1][0]-frame_times[o, seq][0])/2**32
            check(.030 <= dt <= .045, "within-window frame interval")
    counts, weights, seen, main = Counter(), Counter(), set(), set()
    for edge in edges:
        w, a, b, kind = (edge[k] for k in ("window", "a", "b", "kind"))
        pair = tuple(sorted((a, b)))
        fa, fb = local[a], local[b]
        check(a != b and pair not in seen and frame_ids[fa] == w == frame_ids[fb]
              and kind == ("same" if fa == fb else "cross") and 20 <= float(edge["distance_m"]) <= 100,
              "edge identity or length")
        seen.add(pair)
        if kind == "same":
            main.add(fa)
        counts[w, kind] += 1
        denominator = int(edge["weight_denominator"])
        check(denominator > 0, "edge denominator")
        weights[fa[0], kind] += Fraction(1, denominator)
    check(main == frame_ids.keys(), "frame without main edge")
    totals = {}
    for k in ("same", "cross"):
        check(all(counts[w, k] == int(row[k]) for w, row in windows.items()), "window edge count")
        check(all(weights[o, k] == Fraction(1, 16) for o in TRACKS), "track weights")
        totals[k] = sum(counts[w, k] for w in windows)
    actual = dict(tracks=len(by_orbit), windows=len(windows), frames=len(frame_times), spots=len(clocks), **totals)
    check(actual == EXPECTED, "inconsistent counts")
    return dict(totals=actual, windows_by_orbit=dict(sorted(by_orbit.items())),
                windows_with_cross=sum(counts[w, "cross"] > 0 for w in windows), track_weight_each_class="1/16")


def gate():
    code = {n: sha(committed(n)) for n in CODE}
    tip = git("rev-parse", "--verify", BRANCH+"^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", PRE, SNAP)
    git("merge-base", "--is-ancestor", SNAP, tip)
    sources = {}
    for rev, names in ((PRE, ("plan.md", "exclusion.json")), (SNAP, FILES)):
        for name in names:
            sources[name] = git("cat-file", "blob", rev+":"+REGION+name)
            check(sources[name] == git("cat-file", "blob", tip+":"+REGION+name), "changed source "+name)
    readme = sources["README.md"].decode()
    check(all(part in readme for part in (*PIDS, "JACKSONPK01 双右", "96 km", "196.796934°E", "22.053589°N",
                                         "436 窗", "1,015 帧", "3,148 个光斑", "4,202 条同帧", "6,547 条跨帧")),
          "public handoff mismatch")
    audit = json.loads(sources["audit.json"])
    selection = candidate(audit, json.loads(sources["exclusion.json"]))
    counts = geometry(*(rows(sources[n+".csv"]) for n in ("centers", "spots", "edges")),
                      audit["checked"][0]["sides"]["RR"]["chosen"])
    return dict(study="E014", branch=BRANCH, preselection=PRE, snapshot=SNAP,
                source_sha256={n: sha(raw) for n, raw in sources.items()}, code_sha256=code,
                cameras=cameras(sources["cameras.csv"]), selection=selection, **counts)


if __name__ == "__main__":
    result = encode(gate())
    if sys.argv[1:] == ["--record"]:
        with (HERE/"eligibility.json").open("xb") as out:
            out.write(result)
    else:
        check(not sys.argv[1:], "only --record or no arguments")
    print(result.decode(), end="")
