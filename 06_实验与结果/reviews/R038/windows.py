"""从中心、束键和坐标独立重建 E014 窗口、时序、同帧与跨帧图。"""
from collections import Counter, defaultdict
from datetime import date
from fractions import Fraction as Q
from itertools import combinations
from math import cos, radians, sin
import re

from objects import join, require
from space import K, delta, extent, km

T = 2**32
UTC = 10**8


def utc(text):
    dt, tm = text.split("T")
    require(re.fullmatch(r"\d\d:\d\d:\d\d\.\d{8}", tm), "UTC 格式")
    h, m, s = tm.split(":")
    require(int(h) < 24 and int(m) < 60 and int(s[:2]) < 60, "UTC 时分秒")
    return ((date.fromisoformat(dt).toordinal()*24+int(h))*60+int(m))*60*UTC+int(s.replace(".", ""))


def nearest_decimal_gap(tick):
    # 十位小数栅格半格仅 0.2147483648 tick，反向检查永远无法认证原小数。
    rem = tick*10**10 % T
    return min(rem, T-rem)


def read_points(data, region, orbits, logs):
    groups, clocks, points = defaultdict(dict), {}, {}
    epochs, ids = set(), set()
    margin, tick_gap = 1e9, 0
    for r in data["spots"]:
        key = r["local_id"]
        o, seq, slot = map(int, key.split("/"))
        orbit, met, tick, shot = map(int, r["clock_key"].split("/"))
        require(orbit == o and o in orbits and 1 <= seq <= int(logs[o]["frames"])
                and 1 <= shot == slot <= 5 and met >= 0 and 0 <= tick < T, "键范围")
        point = float(r["lon_e"]), float(r["lat_n"])
        require(key == f"{o}/{seq}/{slot}" and key not in points and
                r["clock_key"] == f"{o}/{met}/{tick}/{shot}" and (met, tick, slot) not in ids, "重复或别名")
        tick_gap = max(tick_gap, nearest_decimal_gap(tick))
        ids.add((met, tick, slot))
        frame = met*T+tick, utc(r["utc"]), r["utc"], r["window"]
        require(clocks.setdefault((o, seq), frame) == frame, "同帧时钟或跨窗复用")
        epochs.add((met, tick))
        points[key] = point
        groups[r["window"]][seq, slot] = key
        margin = min(margin, region.margin(point))
    require(margin > 0 and len(epochs) == len(clocks), "时间身份或内区")
    days = {}
    timing = {}
    for o in orbits:
        which = sorted((i, *v) for (orbit, i), v in clocks.items() if orbit == o)
        require(which and which[0][2] >= utc(logs[o]["first"]), "首时刻")
        dates = sorted({v[3][:10] for v in which})
        for day in dates:
            require(days.setdefault(day, o) == o, "轨间重日")
        ticks, offsets, seconds = [], [], []
        for x, y in zip(which, which[1:]):
            skip, dt, du = (y[k]-x[k] for k in range(3))
            require(dt > 0 and du > 0, "时间倒置")
            if x[4] == y[4]:
                require(skip == 1 and 30*T <= dt*1000 <= 45*T and
                        30*UTC <= du*1000 <= 45*UTC, "窗内帧不连续")
                ticks.append(dt*1e3/T)
                seconds.append(du*1e3/UTC)
                offsets.append(abs(dt*UTC-du*T)*1e9/(T*UTC))
        timing[o] = dict(frames=len(which), adjacent=len(ticks), dates=join(dates),
                         min_met_ms=min(ticks), max_met_ms=max(ticks), min_utc_ms=min(seconds),
                         max_utc_ms=max(seconds), max_delta_disagreement_ns=max(offsets))
    return groups, points, timing, dict(unique_clock_keys=len(ids), unique_emissions=len(epochs),
                                       distinct_days=len(days), max_tick_decimal_gap=tick_gap/1e10,
                                       min_point_inset_m=margin)


def reconstruct(coords, region):
    w, e, s, n = extent(coords)
    lon, lat = (w+e)/2, (s+n)/2
    for move in [0]+[d for m in range(1, 66) for d in (m, -m)]:
        center = lon+move/(K*cos(radians(lat))), lat
        guard = region.ring(center)
        if guard <= 0:
            continue
        bearings = [delta(center, p) for p in coords]
        axis = max(dist*max(abs(sin(radians(az))), abs(cos(radians(az)))) for dist, az in bearings)
        if axis <= 75:
            return center, move, guard, axis
    raise ValueError("已选帧组没有可行中心")


def audit_windows(data, region, orbits):
    logs = {int(t["orbit"]): t for t in data["tracks"] if t["rank"] == "3" and t["side"] == "RR"}
    groups, points, timing, stats = read_points(data, region, orbits, logs)
    expected, metrics, windows = {}, {}, {}
    count = Counter()
    pairs_min = (1e9, "", "")
    same_min = 1e9
    band = 1e9
    for c in data["centers"]:
        key = c["window"]
        o, start, size = (int(c[k]) for k in ("orbit", "first_seq", "frames"))
        require(key == f"{o}-{start}-{size}" and 1 <= size <= 3 and key not in windows and key in groups,
                "窗号或帧数")
        block = groups[key]
        frames = set(range(start, start+size))
        require({i for i, _ in block} == frames and all(p.startswith(str(o)+"/") for p in block.values()),
                "窗口成员")
        p, move, guard, axis = reconstruct([points[u] for u in block.values()], region)
        px, py = region.project(p)
        require(int(c["move_m"]) == move and
                km(p, (float(c["lon_e"]), float(c["lat_n"])))*1000 < 1e-6 and
                max(abs(px-float(c["east_m"])), abs(py-float(c["north_m"]))) < 1e-6, "中心或首可行偏移")
        for other, (track, ax, ay) in windows.items():
            pairs_min = min(pairs_min, (max(abs(ax-px), abs(ay-py)), other, key))
            if o == track:
                same_min = min(same_min, abs(ay-py))
        windows[key] = (o, px, py)
        perimeter, fine = region.perimeter(p)
        require(min(perimeter, fine) > 0, "周界越界")
        adjacency, angles = set(), defaultdict(list)
        cnt = Counter()
        for a, b in combinations(sorted(block), 2):
            x, y = block[a], block[b]
            distance, az = delta(points[x], points[y])
            band = min(band, abs(distance-20), abs(distance-100))
            if 20 <= distance <= 100:
                kind = "same" if a[0] == b[0] else "cross"
                cnt[kind] += 1
                expected[x, y] = o, key, kind, (a[0], b[0]), distance, az, int(az//15)
                if kind == "same":
                    angles[a[0]].append(az)
                    adjacency.add((a, b))
        require(set(angles) == frames, "有帧无同帧边")
        multi = sum(any(30 <= abs(a-b) <= 150 for a, b in combinations(v, 2)) for v in angles.values())
        triangles = Counter(a[0] for a, b, d in combinations(sorted(block), 3)
                            if {(a, b), (b, d), (a, d)} <= adjacency)
        counts = dict(multi=multi, closed=len(triangles), triangles=sum(triangles.values()),
                      same=cnt["same"], cross=cnt["cross"])
        require(all(int(c[k]) == v for k, v in counts.items()), "图计数 "+key)
        count.update(counts)
        metrics[key] = dict(orbit=o, points=len(block), move=move, guard=guard, axis=axis,
                            perimeter=perimeter, fine=fine, radial=km(p, region.origin), **counts)
    require(set(groups) == set(windows) and pairs_min[0] >= 180 and same_min >= 180, "窗口隔离")
    require(all(o in orbits for o, _, _ in windows.values()), "未登记轨")
    stats.update(windows=len(windows), total_pairs=len(windows)*(len(windows)-1)//2,
                 min_Linf_m=pairs_min, min_track_north_m=same_min,
                 edge_cut_gap_m=band, shifted=sum(m["move"] != 0 for m in metrics.values()),
                 **count)
    # 对实际几何边独立统计层次，包含所有未跨帧的窗，但其跨帧权重不分摊。
    occ = Counter((o, typ, w, g, sector) for o, w, typ, g, _, _, sector in expected.values())
    bins = Counter(k[:4] for k in occ)
    frame_groups = Counter(k[:3] for k in bins)
    sites = Counter(k[:2] for k in frame_groups)
    totals, by_bin = Counter(), Counter()
    seen = set()
    maxdist = maxaz = 0.
    nearest_bin = 90.
    ties = []
    for row in data["edges"]:
        k = row["a"], row["b"]
        require(k not in seen and k in expected, "重复、错向、多余或跨窗边")
        seen.add(k)
        o, w, typ, group, distance, az, sector = expected[k]
        require((row["window"], row["kind"], int(row["bin15"])) == (w, typ, sector), "边类别或箱号")
        maxdist = max(maxdist, abs(distance-float(row["distance_m"])))
        maxaz = max(maxaz, abs(az-float(row["azimuth_mod180"])))
        if az == 0.:
            require(points[k[0]][0] == points[k[1]][0], "方位边界")
            ties.append(k)
        else:
            nearest_bin = min(nearest_bin, abs(az-round(az/15)*15))
        path = o, typ, w, group, sector
        denom = len(orbits)*sites[path[:2]]*frame_groups[path[:3]]*bins[path[:4]]*occ[path]
        require(int(row["weight_denominator"]) == denom, "权重分母")
        totals[o, typ] += Q(1, denom)
        by_bin[path] += Q(1, denom)
    require(set(expected) == seen and maxdist < 1e-6 and maxaz < 1e-6, "缺边、距离或方位不合")
    require(all(by_bin[k]*bins[k[:4]]*frame_groups[k[:3]]*sites[k[:2]] == Q(1, len(orbits))
                for k in occ), "箱质量不合")
    info = []
    for o in orbits:
        group = [m for m in metrics.values() if m["orbit"] == o]
        require(12 <= len(group) <= 28 and all(totals[o, typ] == Q(1, len(orbits))
                                             for typ in ("same", "cross")), "轨内质量")
        info.append(dict(orbit=o, windows=len(group), cross_windows=sites[o, "cross"], **timing[o],
                         **{k: sum(m[k] for m in group) for k in ("points", "same", "cross", "multi",
                                                                  "closed", "triangles")},
                         same_mass=str(totals[o, "same"]), cross_mass=str(totals[o, "cross"]),
                         min_87m=min(m["guard"] for m in group), max_axis_m=max(m["axis"] for m in group),
                         bound_1m=min(m["perimeter"] for m in group), bound_half_m=min(m["fine"] for m in group)))
    stats.update(max_edge_distance_error_m=maxdist, max_azimuth_error_deg=maxaz,
                 min_nonzero_bin_gap_deg=nearest_bin, north_ties=ties, bins=len(occ), windows_with_cross=sum(m["cross"] > 0
                 for m in metrics.values()), max_point_radius_km=max(km(p, region.origin) for p in points.values()),
                 max_window_radius_cap_km=max(m["radial"] for m in metrics.values())+.121)
    stats.update(min_1m_bound_window=min(metrics, key=lambda w: metrics[w]["perimeter"]),
                 min_guard_window=min(metrics, key=lambda w: metrics[w]["guard"]),
                 max_axis_window=max(metrics, key=lambda w: metrics[w]["axis"]))
    stats["total_adjacent"] = sum(m["adjacent"] for m in info)
    for name, f in (("bound_1m", min), ("bound_half_m", min), ("min_87m", min), ("max_axis_m", max),
                    ("min_met_ms", min), ("max_met_ms", max), ("min_utc_ms", min), ("max_utc_ms", max),
                    ("max_delta_disagreement_ns", max)):
        stats[name] = f(m[name] for m in info)
    return info, stats
