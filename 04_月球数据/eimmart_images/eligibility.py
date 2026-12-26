"""Offline E020 custody gate adapted from next_images at cf4679e, over committed public geometry only."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import io
from itertools import combinations
import json
import math
import subprocess
import sys

from sealed import HERE, ROOT, PIDS, ORBITS, TIMING, check, encode, sha, archive

BASE = "cf4679ee862b69a8dd98eac18e387062d89ac6b2"
SOURCE = "6a8bc27342845f3c6efb8768e7f986051b2384ad"
PRE = "0b5f45adb3db4fdd2a84476586a8a5bb5c2fe562"
SNAP = "b7c22a4f4682b3cec7603544239b3305ad25b180"
HANDOFF = "160d60a3c6e91cd8f9c3d805e95fd478dbb6d812"
REGION = "04_月球数据/eimmart_region/"
FILES = ("PLAN.md", "README.md", "cameras.csv", "centers.csv", "audit.json", "spots.csv",
         "edges.csv", "tracks.csv", "exclusion.json")
CODE = ("PLAN.md", "sealed.py", "eligibility.py", "acquire.py", "test_custody.py", "receipt.py",
        "test_receipt.py")
TRACKS = [1168, 1863, 2038, 3081, 4124, 4992, 6730, 7601, 7773, 8296, 8468, 8991, 9686]
CENTER = [65.623708, 24.1179]
RADIUS = 76
EXPECTED = dict(tracks=13, windows=364, frames=883, spots=3374, same=5648, cross=8179)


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


def candidate(audit, exclusion, tracks, old, prior, queue):
    chosen = audit["selection"]
    site, = audit["checked"]
    rr = site["sides"]["RR"]
    check(audit["authorized_rdr"] is False and audit["source_commit"] == SOURCE
          and exclusion["source_commit"] == SOURCE and exclusion["rdr_authorized"] is False
          and exclusion["trial"] == "E020" and audit["weight_per_orbit_per_kind"] == "1/13", "scope")
    item, = [r for r in queue if r["rank"] == "4"]
    main = [p[:-2] for p in PIDS]
    related = {"M152445210": 7600, "M152451994": 7601}
    check(item["ifpasp"] == "NAC_IFPASP_24118N065624_1" and item["name"] == site["site"]
          == chosen["site"] == "EIMMARTA" and site["rank"] == chosen["rank"] == 4
          and [float(item["x"]), float(item["y"])] == site["xy"] == CENTER and site["km"] == RADIUS
          and [item["image1"], item["image2"]] == main
          and item["exclude_observations"].split("|") == site["observations"] == main+list(related)
          and site["camera_orbits"] == list(ORBITS.values()) and site["related_orbits"] == related
          and not site["unresolved"], "queue and identity")
    check(chosen["side"] == "RR" and chosen["mode"] == rr["decision"] == "all tracks"
          and chosen["N"] == 13 and chosen["orbits"] == sorted(rr["eligible"]) == TRACKS
          and all(chosen[k] == EXPECTED[k] for k in ("windows", "frames", "spots", "same", "cross")),
          "selection")
    hits = {int(t["orbit"]) for t in tracks}
    check(len(hits) == len(tracks) == 29 and sorted(hits) == site["all_query_orbits"]
          and all(t["rank"] == "4" and t["side"] == "RR" for t in tracks)
          and sorted(int(t["orbit"]) for t in tracks if t["reason"] == "eligible") == TRACKS
          and sum(int(t["queried"]) for t in tracks) == site["count"] == 53119, "query coverage")
    locked = hits | set(ORBITS.values()) | set(related.values())
    obs = set(site["observations"])
    check(len(locked) == 32 and sorted(locked) == exclusion["new_orbits"]
          and sorted(obs) == exclusion["new_observations"] and
          sorted(hits & set(related.values())) == site["overlap_related_query"]
          == exclusion["internal_related_query"] == [7601] and 7601 in TRACKS, "internal reuse")
    old_ids = set(old["orbit_exclusions"]) | set(prior["blocked_orbits"])
    old_obs = set(old["observations_both_sides"]) | set(prior["blocked_observations_both_sides"])
    check(locked.isdisjoint(old_ids) and obs.isdisjoint(old_obs)
          and not exclusion["overlaps_previous_orbits"] and not exclusion["overlaps_previous_observations"]
          and sorted(locked | old_ids) == exclusion["orbit_exclusions"]
          and sorted(obs | old_obs) == exclusion["observations_both_sides"], "legacy overlap")
    centers = old["centers_east_north"]+[prior["center_east_north"]]
    radii = old["legacy_disk_km"]+[prior["radius_km"]]
    check(exclusion["centers_east_north"] == centers+[CENTER] and
          exclusion["legacy_disk_km"] == radii+[RADIUS] and exclusion["monthly_series_control_unknown"]
          and old["center_buffer_deg"] == exclusion["center_buffer_deg"] == 8, "disk identities")
    sep = [distance_deg(x, CENTER) for x in centers]
    gaps = [math.radians(a)*1737.4-r-RADIUS for a, r in zip(sep, radii, strict=True)]
    check(len(gaps) == 6 and min(gaps) > 0 and min(sep) > 8
          and abs(min(gaps)-exclusion["min_gap_km"]) < 1.e-6
          and abs(min(sep)-exclusion["min_old_center_deg"]) < 1.e-7, "legacy disks")
    w, e, s, n = site["west_east_south_north"]
    check(all(inside((x, y)) for x in (w, e) for y in (s, n)), "query box")
    return dict(site="EIMMARTA", rank=4, side="RR", center_east_north=CENTER, radius_km=RADIUS,
                chosen_tracks=TRACKS, blocked_orbits=sorted(locked), query_tracks=len(hits),
                blocked_observations_both_sides=sorted(obs), internal_related_query=[7601],
                excluded_old_orbits=len(old_ids), excluded_old_obs=len(old_obs),
                min_old_disk_gap_km=round(min(gaps), 6), prior_identity_conflicts=0,
                unknown_control_exposure=True, rdr_authorized=False)


def cameras(data, original):
    selected = rows(data)
    check([r["pid"] for r in selected] == list(PIDS)
          and selected == [r for r in rows(original) if r["pid"] in PIDS], "RR handoff")
    result = {}
    for row in selected:
        pid = row["pid"]
        start, stop, preroll = TIMING[pid]
        fixed = dict(rank="4", frame="RIGHT", orbit=str(ORBITS[pid]), summing="1", bits="16", quality="0",
                     sample_type="LSB_INTEGER", width="5064", lines="52224", version="v1.9",
                     cdr=archive(pid, ".IMG"), flight="-X", sclk=preroll, start=start, stop=stop,
                     label_ms="0.422933", exposure_s="0.00042293333333333333")
        check(all(row[k] == v for k, v in fixed.items()), "camera "+pid)
        for key in ("Upper left", "Upper right", "Lower left", "Lower right"):
            check(inside([float(row[key+"_E"]), float(row[key+"_N"])]), "camera footprint")
        result[pid] = fixed
    return result


def all_edges(spots):
    groups = defaultdict(list)
    for p in spots:
        groups[p["window"]].append(p)
    expected = {}
    for w, points in groups.items():
        for a, b in combinations(points, 2):
            x, y = [(float(s["lon_e"]), float(s["lat_n"])) for s in (a, b)]
            distance = math.radians(distance_deg(x, y))*1737400
            if not 20 <= distance <= 100:
                continue
            lat, lat2, dl = map(math.radians, (x[1], y[1], y[0]-x[0]))
            east = math.cos(lat2)*math.sin(dl)
            north = math.cos(lat)*math.sin(lat2)-math.sin(lat)*math.cos(lat2)*math.cos(dl)
            angle = math.degrees(math.atan2(east, north)) % 180
            expected[w, a["local_id"], b["local_id"]] = distance, angle
    return expected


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
    check(by_orbit == {int(k): v for k, v in chosen.items()} == {o: 28 for o in TRACKS},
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
    expected = all_edges(spots)
    win, groups, bins = (defaultdict(set) for _ in range(3))
    entries, denoms = Counter(), []
    for edge in edges:
        w, a, b, kind = (edge[k] for k in ("window", "a", "b", "kind"))
        pair = tuple(sorted((a, b)))
        fa, fb = local[a], local[b]
        check(a != b and pair not in seen and frame_ids[fa] == w == frame_ids[fb]
              and kind == ("same" if fa == fb else "cross") and 20 <= float(edge["distance_m"]) <= 100,
              "edge identity or length")
        check(tuple(map(int, a.split("/"))) < tuple(map(int, b.split("/"))), "edge direction")
        distance, angle = expected.pop((w, a, b))
        sector = int(edge["bin15"])
        check(abs(distance-float(edge["distance_m"])) < 1.e-5
              and abs(angle-float(edge["azimuth_mod180"])) < 1.e-5 and int(angle//15) == sector,
              "edge geometry")
        u, v = (fa[0], kind), (fa[1], fb[1])
        win[u].add(w)
        groups[u, w].add(v)
        bins[u, w, v].add(sector)
        entries[u, w, v, sector] += 1
        denoms.append((u, w, v, sector, int(edge["weight_denominator"])))
        seen.add(pair)
        if kind == "same":
            main.add(fa)
        counts[w, kind] += 1
        denominator = int(edge["weight_denominator"])
        check(denominator > 0, "edge denominator")
        weights[fa[0], kind] += Fraction(1, denominator)
    check(not expected and main == frame_ids.keys(), "incomplete edge coverage")
    for u, w, v, sector, den in denoms:
        check(den == 13*len(win[u])*len(groups[u, w])*len(bins[u, w, v])*entries[u, w, v, sector],
              "edge weight hierarchy")
    totals = {}
    for k in ("same", "cross"):
        check(all(counts[w, k] == int(row[k]) for w, row in windows.items()), "window edge count")
        check(all(weights[o, k] == Fraction(1, 13) for o in TRACKS), "track weights")
        totals[k] = sum(counts[w, k] for w in windows)
    actual = dict(tracks=len(by_orbit), windows=len(windows), frames=len(frame_times), spots=len(clocks), **totals)
    check(actual == EXPECTED, "inconsistent counts")
    return dict(totals=actual, windows_by_orbit=dict(sorted(by_orbit.items())),
                windows_with_cross=sum(counts[w, "cross"] > 0 for w in windows), track_weight_each_class="1/13")


def gate():
    code = {n: sha(committed(n)) for n in CODE}
    for older, newer in ((SOURCE, BASE), (SOURCE, PRE), (PRE, SNAP), (SNAP, HANDOFF), (BASE, "HEAD")):
        git("merge-base", "--is-ancestor", older, newer)
    blobs = {}
    for name in FILES:
        key = REGION+name
        blobs[name] = git("cat-file", "blob", SNAP+":"+key)
        check(blobs[name] == git("cat-file", "blob", HANDOFF+":"+key), "changed handoff "+name)
    check(blobs["PLAN.md"] == git("cat-file", "blob", PRE+":"+REGION+"PLAN.md"), "changed plan")
    for name in ("queue.csv", "cameras.csv", "exclusion.json", "audit.json"):
        key = "04_月球数据/next_region/"+name
        blobs["original/"+name] = git("cat-file", "blob", SOURCE+":"+key)
        check(blobs["original/"+name] == git("cat-file", "blob", BASE+":"+key), "prior source drift")
    blobs["prior"] = git("cat-file", "blob", BASE+":04_月球数据/next_images/eligibility.json")
    audit = json.loads(blobs["audit.json"])
    check(audit["checked"] == [s for s in json.loads(blobs["original/audit.json"])["checked"]
                              if s["rank"] == 4], "prior horizontal identity")
    selection = candidate(audit, json.loads(blobs["exclusion.json"]), rows(blobs["tracks.csv"]),
                          json.loads(blobs["original/exclusion.json"]), json.loads(blobs["prior"])["selection"],
                          rows(blobs["original/queue.csv"]))
    counts = geometry(*(rows(blobs[n+".csv"]) for n in ("centers", "spots", "edges")),
                      audit["checked"][0]["sides"]["RR"]["chosen"])
    return dict(study="E020", base=BASE, preselection=PRE, snapshot=SNAP, handoff=HANDOFF,
                source_sha256={n: sha(raw) for n, raw in blobs.items()}, code_sha256=code,
                cameras=cameras(blobs["cameras.csv"], blobs["original/cameras.csv"]), selection=selection,
                **counts)


if __name__ == "__main__":
    result = encode(gate())
    if sys.argv[1:] == ["--record"]:
        with (HERE/"eligibility.json").open("xb") as out:
            out.write(result)
    else:
        check(not sys.argv[1:] and result == committed("eligibility.json"), "eligibility record")
    print(result.decode(), end="")
