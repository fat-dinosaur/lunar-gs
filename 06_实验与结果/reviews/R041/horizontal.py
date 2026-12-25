"""Fixed public geometry only. Reconstruct every edge and denominator before opening a seal."""
import csv
import io
import math
import subprocess
from collections import Counter
from datetime import datetime
from fractions import Fraction
from itertools import combinations

from identity import GEO, HERE, IDS, PINS, check, sha

R = 1737400.


def roster():
    tables = []
    for name in GEO:
        raw = subprocess.check_output(
            ["git", "--no-replace-objects", "--no-lazy-fetch", "cat-file", "blob", PINS["image"]+":"+name],
            cwd=HERE.parents[2])
        check(sha(raw) == PINS["files"][name], "geometry pin "+name)
        tables.append(list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))))
    rows = reconstruct(*tables)
    positions = [s["position"] for s in rows]
    check([p["key"] for p in positions] == IDS and len({p["orbit"] for p in positions}) == 16 and
          sum(p["frames"] for p in positions) == 1015 and sum(len(s["beams"]) for s in rows) == 3148 and
          sum(len(s["edges"]) for s in rows) == 4202 and sum(len(s["cross"]) for s in rows) == 6547,
          "frozen denominator")
    return rows


def arc(a, b):
    lat, other = map(math.radians, (a["lat_N"], b["lat_N"]))
    lon = math.radians(b["lon_E"]-a["lon_E"])
    east = math.cos(other)*math.sin(lon)
    north = math.cos(lat)*math.sin(other)-math.sin(lat)*math.cos(other)*math.cos(lon)
    dot = math.sin(lat)*math.sin(other)+math.cos(lat)*math.cos(other)*math.cos(lon)
    return R*math.atan2(math.hypot(east, north), dot), math.degrees(math.atan2(east, north)) % 180.


def chart(lon, lat, center):
    east = math.radians((lon-center["lon_E"]+180) % 360-180)*math.cos(math.radians(center["lat_N"]))
    south = math.radians(center["lat_N"]-lat)
    check(max(abs(east), abs(south))*R+8.500001 < 96., "pressure outside preflight")
    return [east*R, south*R]


def reconstruct(centers, spots, edges):
    windows, clocks, ticks, labels = {}, {}, set(), set()
    for i, c in enumerate(centers, 1):
        site = c["window"]
        o, first, n = (int(c[k]) for k in ("orbit", "first_seq", "frames"))
        check(site not in windows and site == f"{o}-{first}-{n}" and 1 <= n <= 3 and first >= 1,
              "window identity")
        pos = dict(key=f"{i:03d}", site=site, orbit=o, frames=n, lon_E=float(c["lon_e"]),
                   lat_N=float(c["lat_n"]), point_keys=[], same_edges=int(c["same"]))
        windows[site] = dict(position=pos, beams={}, edges=[], cross=[], clock_keys={}, first=first,
                             cross_count=int(c["cross"]))
    for row in spots:
        w = windows[row["window"]]
        pos, k = w["position"], row["local_id"]
        o, seq, slot = map(int, k.split("/"))
        oid, met, tick, shot = map(int, row["clock_key"].split("/"))
        check(o == oid == pos["orbit"] and 1 <= shot == slot <= 5 and k not in labels and
              k == f"{o}/{seq}/{slot}" and row["clock_key"] == f"{o}/{met}/{tick}/{shot}" and
              met >= 0 and 0 <= tick < 2**32 and (met, tick, shot) not in ticks, "clock identity")
        labels.add(k)
        ticks.add((met, tick, shot))
        epoch = (met*2**32+tick, row["utc"], row["window"])
        check(clocks.setdefault((o, seq), epoch) == epoch, "inconsistent frame")
        pos["point_keys"].append(k)
        lon, lat = float(row["lon_e"]), float(row["lat_n"])
        w["clock_keys"][k] = row["clock_key"]
        w["beams"][k] = dict(key=k, record=seq, spot=slot, lon_E=lon, lat_N=lat,
                             es_m=chart(lon, lat, pos))
    check(len(clocks) == len({v[0] for v in clocks.values()}), "duplicate emission")
    expected = {}
    for site, w in windows.items():
        p, points = w["position"], w["beams"]
        o = p["orbit"]
        seqs = sorted({x["record"] for x in points.values()})
        check(seqs == list(range(w["first"], w["first"]+p["frames"])), "frame sequence")
        for i in seqs[1:]:
            a, b = clocks[o, i-1], clocks[o, i]
            dt = (datetime.fromisoformat(b[1])-datetime.fromisoformat(a[1])).total_seconds()
            check(.030 <= (b[0]-a[0])/2**32 <= .045 and .030 <= dt <= .045, "time gap")
        for a, b in combinations(sorted(points.values(), key=lambda v: (v["record"], v["spot"])), 2):
            d, az = arc(a, b)
            if 20 <= d <= 100:
                g = a["record"], b["record"]
                kind = "same" if g[0] == g[1] else "cross"
                path = kind, o, site, g, int(az//15)
                expected[a["key"], b["key"]] = path, d, az
    groups = Counter(path for path, _, _ in expected.values())
    bins = Counter(k[:-1] for k in groups)
    frames = Counter(k[:-1] for k in bins)
    counts = Counter(k[:-1] for k in frames)
    mass = Counter()
    n = len({w["position"]["orbit"] for w in windows.values()})
    for row in edges:
        a, b = row["a"], row["b"]
        check((a, b) in expected, "duplicate, extra or reversed edge")
        path, dist, az = expected.pop((a, b))
        kind, o, site, _, sector = path
        den = n*counts[path[:2]]*frames[path[:3]]*bins[path[:4]]*groups[path]
        check((row["kind"], row["window"], int(row["bin15"]), int(row["weight_denominator"])) ==
              (kind, site, sector, den) and abs(float(row["distance_m"])-dist) < 1e-6 and
              abs(float(row["azimuth_mod180"])-az) < 1e-6, "edge geometry or weight")
        mass[kind, o] += Fraction(1, den)
        w = windows[site]
        length = math.dist(w["beams"][a]["es_m"], w["beams"][b]["es_m"])
        w["edges" if kind == "same" else "cross"].append(
            dict(key_a=a, key_b=b, bin15=sector, inv_weight=den, baseline_m=length))
    check(not expected and len(mass) == 2*n and set(mass.values()) == {Fraction(1, n)}, "edge mass")
    for w in windows.values():
        p, beams = w["position"], w["beams"]
        order = list(dict.fromkeys(q["record"] for q in beams.values()))
        w["edges"].sort(key=lambda edge: order.index(beams[edge["key_a"]]["record"]))
        check(len(w["edges"]) == p["same_edges"] and len(w["cross"]) == w["cross_count"] and
              {beams[e["key_a"]]["record"] for e in w["edges"]} == set(order), "edge counts")
    return list(windows.values())
