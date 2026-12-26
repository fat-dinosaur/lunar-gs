"""仅据预案和公开投影小表恢复目录顺序、双侧内区、轨道门槛与裁决。"""
from collections import Counter
from itertools import combinations
from math import ceil, cos, dist, floor, radians, sin
import re
from urllib.parse import parse_qs, urlsplit

from objects import OLD, join, require
from space import K, Region, corners, extent, km


def approximation(name):
    m = re.fullmatch(r"NAC_IFPASP_(\d{5})([NS])(\d{6})_\d+", name)
    require(m, "无法解读目录标识")
    return int(m[3])/1000, int(m[1])/1000*(1 if m[2] == "N" else -1)



def audit_catalog_rows(d, positions):
    """从名称编码的近似位置核验已披露目录行。空名次没有完整排序信息。"""
    anchors = d["lock"]["centers_east_north"]
    rows = []
    for row in d["discovery"]:
        x, y = p = approximation(row["ifpasp"])
        rank, reason = row["rank"], row["reason"]
        old_two = min(km(p, c) for c in anchors[:2])
        old_five = min(km(p, c) for c in anchors)
        sep, neighbor = min((km(p, q), i) for i, q in positions.items() if str(i) != rank)
        if old_two < 8*K/1000:
            check = "previous buffer"
        elif row["name"].startswith(("APOLLO", "LUNA", "SURVEYOR")):
            check = "historic landing site"
        elif rank:
            require(sep >= 100, "保留项距离")
            check = ("previous area" if old_five <= 8*K/1000 else
                     "batch" if int(rank) in {int(q["rank"]) for q in d["queue"]} else "outside next batch")
        elif reason == "100km deduplication":
            require(sep < 100, "未找到百公里近邻")
            check = "neighbor only"
        else:
            require(reason == "epoch/angle/latitude/area", "未识别目录原因")
            check = "source fields needed"
        require(check == reason or check in {"neighbor only", "source fields needed"}, "目录原因不合")
        rows.append(dict(**row, approx_lon=x, approx_lat=y, prior_two_km=old_two, prior_five_km=old_five,
                         nearest_rank=neighbor, distance_km=sep, check=check))
    return rows

def catalog(d):
    lock, log, queue = d["lock"], d["discovery"], d["queue"]
    require(lock["source_commit"] == OLD and lock["catalog_rank_skip"] == [1, 2]
            and lock["max_sites"] == len(queue) == 12 and not lock["rdr_authorized"], "预筛约定")
    require(len(log) == len({r["name"] for r in log}) == 223, "目录行")
    ranked = sorted((int(r["rank"]), r) for r in log if r["rank"])
    require([i for i, _ in ranked] == list(range(1, 73)), "名次")
    seen = Counter(r["ifpasp"] for r in log)
    # 仅为 IFPASP 名称编码的约 0.001 度位置检查，不替代未发布的 DBF。
    positions = {n: approximation(r["ifpasp"]) for n, r in ranked}
    for reg in d["regions"]:
        r = dict(ranked)[reg["discovery_rank"]]
        require(reg["ifpasp"] == r["ifpasp"] and reg["dtm"] == "NAC_DTM_"+r["name"], "前两站")
    min_sep = min(km(a, b) for a, b in combinations(positions.values(), 2))
    old = [n for n, pos in positions.items()
           if min(km(pos, c) for c in lock["centers_east_north"]) <= K*8/1000]
    require(old == [n for n, r in ranked if r["reason"] == "previous area"], "旧区域名次")
    seq = [n for n, _ in ranked if n not in old][:12]
    require(seq == [n for n, r in ranked if r["reason"] == "batch"] == [int(q["rank"]) for q in queue],
            "批次")
    prev = None
    for n, q in zip(seq, queue):
        r = ranked[n-1][1]
        x, y, area, a = map(float, (q["x"], q["y"], q["km2"], q["angle"]))
        require((q["name"], q["ifpasp"]) == (r["name"], r["ifpasp"]) and
                km((x, y), positions[n]) < .05, "目录对应")
        score = min(area, 200)*sin(radians(a))*cos(radians(y))
        order = (not bool(q["near"]), -score, q["name"])
        require(q["tier"] == "1" and abs(y) <= 50 and area >= 40 and 15 <= a <= 50 and
                abs(score-float(q["score"])) < 1e-10 and (prev is None or prev <= order), "分档或分数")
        prev = order
    jackson = d["public"]["checked"][0]
    return audit_catalog_rows(d, positions), dict(reasons=Counter(r["reason"] for r in log), distinct_ifpasp=len(seen),
                duplicate_rows=[r for r in log if seen[r["ifpasp"]] > 1], rejected_old_ranks=old,
                approximate_min_pair_km=min_sep, approximate_nearest_other_km=min(km(jackson["xy"],
                approximation(row["ifpasp"])) for row in log if row["name"] != jackson["site"]))


def receipts(d):
    records = d["requests"]
    counts = Counter(r["status"] for r in records)
    charged = sum(int(r["charge"]) for r in records)
    delay = min(float(b["start"])-float(a["end"]) for a, b in zip(records, records[1:]))
    require(all(float(r["start"]) <= float(r["end"]) for r in records)
            and charged == d["public"]["charged_bytes"] < 600000000 and delay >= 1.3 and
            len(records) == d["public"]["requests"], "请求约束")
    for r, w in zip(records[:5], d["old_sources"][:5], strict=True):
        require(r["name"] == w["file"] and r["saved_sha256"] == w["sha256"], "目录版本")
    accepted = {}
    for i, r in enumerate(records):
        if r["status"] == "0":
            require(any(q["name"] == r["name"] and q["url"] == r["url"] and q["status"] != "0"
                        for q in records[i+1:]), "失败未恢复")
        elif not r["name"].startswith("status"):
            require(r["name"] not in accepted and re.fullmatch("[0-9a-f]{64}", r["saved_sha256"]),
                    "重复成功或摘要")
            accepted[r["name"]] = (i, r)
    for row in d["cameras"]:
        pid = row["pid"]
        start, h = accepted[pid+".head"]
        end, tail = accepted[pid+".tail"]
        require(start < end and h["range"].startswith("bytes 0-2047/") and
                tail["range"].startswith("bytes 2048-5063/") and h["status"] == tail["status"] == "206"
                and h["url"] == tail["url"] == row["cdr"], "相机范围声明")
    return accepted, dict(counts=counts, charged_bytes=charged, min_logged_gap_s=delay)


def tracks(d, item, side, spec):
    group = [x for x in d["tracks"] if int(x["rank"]) == item["rank"] and x["side"] == side]
    known = sorted(int(r["orbit"]) for r in group)
    require(known == sorted(set(item["all_query_orbits"])) and
            sum(int(r["queried"]) for r in group) == item["count"], "查询轨号或总行数")
    passed, days = [], []
    for r in group:
        o = int(r["orbit"])
        f = int(r["frames"])
        require(0 <= f <= int(r["inside"]) <= int(r["low"]) <= int(r["queried"]) and
                int(r["inside"]) <= 5*f, "轨摘要计数")
        usable = f >= 10 and float(r["north_m"]) >= 500 and o not in item["camera_orbits"]
        require(usable == (r["reason"] == "eligible"), "资格")
        if usable:
            passed.append(o)
            days.append(r["first"][:10])
    require(sorted(passed) == sorted(spec["eligible"]) and len(set(days)) == len(passed), "合格轨或日期")
    impossible = []
    if len(passed) < 8:
        decision = "fewer than 8"
    else:
        cap = spec["capacity"]
        require(set(map(int, cap)) == set(passed), "容量轨不全")
        for o in passed:
            b = cap[str(o)]
            require(0 <= b["max_north"] <= b["windows"] and 0 <= b["cross"] <= b["windows"], "容量范围")
            if b["max_north"] < 12 or not b["cross"]:
                impossible.append(o)
        if impossible:
            decision = "insufficient north spacing or no cross frame edge"
        else:
            require(set(map(int, spec["chosen"])) == set(passed) and
                    all(12 <= v <= min(28, cap[k]["max_north"]) for k, v in spec["chosen"].items()),
                    "全轨见证计数")
            decision = "all tracks"
    require(spec["decision"] == decision, "侧裁决")
    return passed, impossible, decision


def check_batch(d):
    catalog_rows, report = catalog(d)
    log, report["requests"] = receipts(d)
    regions, outputs, choices, hits, caps = {}, [], [], {}, []
    max_vertex = max_axes = max_rect = max_area = 0.
    checked = d["public"]["checked"]
    require(len(d["cameras"]) == len({r["pid"] for r in d["cameras"]}) == 48, "相机数")
    for q, item in zip(d["queue"], checked, strict=True):
        rank, xy = int(q["rank"]), item["xy"]
        main = {q["image1"], q["image2"]}
        cams = [m for m in d["cameras"] if int(m["rank"]) == rank]
        require((rank, q["name"], xy) == (item["rank"], item["site"], [float(q["x"]), float(q["y"])])
                and len(cams) == 4 and len(main) == 2, "主对")
        require({m["pid"] for m in cams} == {p+s for p in main for s in ("LC", "RC")}, "相机侧")
        mapping = {}
        for m in cams:
            pid = m["pid"]
            require(m["frame"] == ("LEFT" if pid.endswith("LC") else "RIGHT") and
                    [m[k] for k in ("summing", "bits", "width", "quality", "version", "sample_type")] ==
                    ["1", "16", "5064", "0", "v1.9", "LSB_INTEGER"] and
                    2010 <= int(m["start"][:4]) <= 2013 and m["start"] < m["stop"] and
                    mapping.setdefault(pid[:-2], int(m["orbit"])) == int(m["orbit"]), "元数据或拍摄轨")
        for idx in ("1", "2"):
            require(q["path"+idx].endswith("/"+q["image"+idx]+"LE.IMG"), "主对元数据路径")
        require(len(set(mapping.values())) == 2 and sorted(mapping.values()) == sorted(item["camera_orbits"]),
                "异轨")
        related = item["related_orbits"]
        require(main.isdisjoint(related) and set(mapping) | set(related) == set(item["observations"]) ==
                set(q["exclude_observations"].split("|")) and not item["unresolved"], "关联观测")
        near = q["near"].split("|") if q["near"] else []
        require(len(related) == 2*len(near), "关联对数")
        for name in near:
            east, north = approximation(name)
            require(abs(east-xy[0])*K*cos(radians(xy[1])) <= 3000 and
                    abs(north-xy[1])*K <= 15000, "目录近邻不合")
        allids = {**mapping, **related}
        image_rows = [(log[k+".html"][0], k) for k in [m["pid"] for m in cams]]
        related_rows = [(log[k+"LC.html"][0], k) for k in related]
        late = []
        if item["sides"]:
            ix, event = log[f"job{rank}.xml"]
            require(max(i for i, _ in image_rows) < ix and
                    max(log[m["pid"]+".tail"][0] for m in cams) < ix, "先查相机")
            late = [k for i, k in related_rows if i > ix]
            params = parse_qs(urlsplit(event["url"]).query)
            box = [float(params[k][0]) for k in ("westernlon", "easternlon", "minlat", "maxlat")]
            require(box == item["west_east_south_north"], "日志框不合")
        else:
            require(f"job{rank}.xml" not in log and not item["all_query_orbits"], "不合格仍查询")
        bound = max(abs(x-xy[0])+abs(y-xy[1]) for m in cams for x, y in corners(m))*K/1000+50
        require(ceil(bound) == item["km"], "保护圆")
        queries = set(item["all_query_orbits"])
        hits[rank] = queries | set(allids.values())
        overlap = queries & set(related.values())
        require(sorted(overlap) == item["overlap_related_query"] and
                queries.isdisjoint(mapping.values()), "关联轨或主轨重合")
        polygons = []
        for side in ("LL", "RR"):
            pair = [m for m in cams if m["pid"][-2] == side[0]]
            region = Region(xy, pair)
            regions[rank, side] = region
            passed, bad, veto = [], [], []
            outcome = "narrow"
            if region.allowed:
                spec = item["sides"][side]
                polygons.extend(region.lonlat)
                vertices = [region.project(v) for v in spec["lon_lat"]]
                require(len(vertices) == len(region.polygon), "角点数量")
                max_vertex = max(max_vertex, *(min(dist(v, w) for w in region.polygon) for v in vertices))
                max_axes = max(max_axes, dist(region.axes, spec["guaranteed_xy_km"])*1000)
                max_rect = max(max_rect, dist(region.rect, spec["rect_wnes"])*K)
                max_area = max(max_area, abs(region.area-spec["area"]))
                passed, bad, outcome = tracks(d, item, side, spec)
                # 与原候选池和 DP 无关的上界。每帧先扣一束，余束每个最多让一帧进入窗口。
                for t in d["tracks"]:
                    o = int(t["orbit"])
                    if int(t["rank"]) != rank or t["side"] != side or o not in passed:
                        continue
                    n, f, span = int(t["inside"]), int(t["frames"]), float(t["north_m"])
                    paired = min(f, n-f)
                    space = 1+floor((span+.001)/180)
                    weak = min(paired, space)
                    hard = max(0, min(paired-1, space))
                    if weak < 12:
                        veto.append(o)
                    chosen = spec.get("chosen", {}).get(str(o), 0)
                    require(chosen <= hard, "超过必要条件上界")
                    caps.append(dict(rank=rank, side=side, orbit=o, spots=n, frames=f, north_m=span,
                                     paired_frame_cap=paired, north_cap=space, relaxed_cap=weak,
                                     with_cross_cap=hard, reported_chosen=chosen or ""))
                require(len(passed) < 8 or (bool(veto) == (outcome != "all tracks")), "容量上界或报告不合")
                if outcome == "all tracks":
                    choices.append((len(passed) != 8, rank, -region.area, side))
            else:
                require(side in item["omitted"] and side not in item["sides"], "窄侧")
            outputs.append(dict(rank=rank, site=q["name"], side=side, area_km2=region.area,
                                inner_width_km=region.axes[0], inner_height_km=region.axes[1],
                                radius_unrounded_km=bound, radius_km=item["km"],
                                cameras=join(f"{i}/{o}" for i, o in mapping.items()),
                                related=join(f"{i}/{o}" for i, o in related.items()),
                                after_query=join(late), overlap=join(overlap), query_orbits=len(queries),
                                eligible=len(passed) if region.allowed else "", eligible_ids=join(passed),
                                reported_windows=sum(spec["chosen"].values()) if outcome == "all tracks" else "",
                                independent_veto=join(veto),
                                reported_capacity_veto=join(bad), outcome=outcome))
        if polygons:
            w, e, s, n = extent(polygons)
            require(box == [floor(w*1000)/1000, ceil(e*1000)/1000, floor(s*1000)/1000, ceil(n*1000)/1000],
                    "向外舍入")
    chosen = min(choices)
    require((chosen[1], chosen[3]) == (3, "RR") and max_vertex < 1e-5 and max_axes < 1e-3
            and max_rect < 1e-3 and max_area < 1e-7, "首选或几何交叉核对")
    require(len(caps) == sum(r["reason"] == "eligible" for r in d["tracks"]), "资格总量")
    require(len(d["tracks"]) == sum(o["query_orbits"] for o in outputs if o["outcome"] != "narrow"),
            "轨摘要总数")
    report.update(outcome_counts=Counter(o["outcome"] for o in outputs), max_vertex_error_m=max_vertex, max_axes_error_m=max_axes, max_rect_error_bound_m=max_rect,
                  max_area_error_km2=max_area, cross_site_orbits={f"{a}-{b}": sorted(hits[a] & hits[b])
                  for a, b in combinations(hits, 2) if hits[a] & hits[b]},
                  passed_order=[[q[1], q[3]] for q in sorted(choices)],
                  total_projected_rows=sum(t.get("count", 0) for t in checked),
                  query_orbits=sum(len(t["all_query_orbits"]) for t in checked))
    return regions[3, "RR"], outputs, caps, report, catalog_rows
