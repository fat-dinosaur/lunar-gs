"""在白名单元数据路径上向历史递归，逐版本提取公开轨号、观测基号和水平位置。"""
from collections import defaultdict
import json
import re

from objects import BASE, MAIN, DATA, git, grab, digest, read_csv, join, require
from space import arc_box, corners, extent, km

# (轨号列，影像标识列，经纬列)；无列留空。不取样品像元、测值、测高表或评分输出。
FIELDS = {
    "altimetry/manifest": ("orbit", "", ""),
    "altimetry/windows": ("orbit", "", ""),
    "independence/lola_tracks": ("orbit", "", ""),
    "independence/lalt": ("", "", "lon_e lat_n"),
    "01_基础知识/control_audit/exposure_ranges": ("orbit", "", ""),
    "01_基础知识/control_audit/crosswalk": ("orbit", "", ""),
    "orbit/scenes": ("ORBIT_NUMBER", "PRODUCT_ID", ""),
    "imagery/manifest": ("orbit", "product", "center_longitude_deg center_latitude_deg"),
    "transfer/scenes": ("ORBIT_NUMBER", "PRODUCT_ID", ""),
    "tiles/centres": ("", "", "lon_deg lat_deg"),
    "transfer_tiles/centres": ("", "", "lon_deg lat_deg"),
    "transfer_orbit/reserved_sites": ("", "", "lon_e_deg lat_deg"),
    "lalt_sites/ranking": ("orbits", "nac_ids", "center_lon_E center_lat_N"),
    "lalt_sites/passages": ("", "", "mid_lon_E mid_lat_N"),
    "lalt_orbit/track_windows": ("", "", "lon_E lat_N"),
    "new_region/cameras": ("orbit", "pid", ""),
    "new_region/tracks": ("orbit", "", ""),
    "lunokhod_sites/centers": ("orbit", "", "lon_e_deg lat_n_deg"),
    "lunokhod_sites/points": ("orbit", "", "lon_e_deg lat_n_deg"),
    "lunokhod_sites/candidates": ("orbit", "", ""),
    "lunokhod_orbit/station_windows": ("orbit", "", "lon_e_deg lat_n_deg"),
    "reiner_sites/candidates": ("orbit", "", ""),
    "validation_design/orbits": ("orbit", "", ""),
}
LOCKS = ("lunokhod_sites/lock", "reiner_sites/lock")


def history():
    names = {("" if k.startswith("01_") else DATA)+k+".csv": k for k in FIELDS}
    names.update({DATA+n+".json": n for n in LOCKS})
    log = git("rev-list", "--full-history", "--objects", MAIN, BASE, "--", *names).decode().splitlines()
    paths = {r[:40]: names[r[41:]] for r in log if r[41:] in names}
    require(set(paths.values()) == set(names.values()), "历史元数据路径不全")
    return [(paths[h], h, b) for h, b in sorted(grab(paths).items(), key=lambda e: (paths[e[0]], e[0]))]


def extract(name, raw, data):
    points, boxes, orbits, images = [], [], set(), set()
    if name in LOCKS:
        obj = json.loads(raw)
        orbits.update(obj["exclude_full_lola_orbits"]+obj["exclude_nac_orbits"])
        images.update(obj["exclude_nac_observations_both_sides"])
        xy = obj["center_lon_lat"]
        points.append(xy)
        reg, = [s for s in data["regions"] if s["center_lon_lat"] == xy]
        boxes.append(reg["gds_wesn"])
        for rel in reg["other_epoch_catalog_only"]:
            points.append([rel["east"], rel["north"]])
        require(set(reg["gds_all_orbits"]+reg["nac_orbits"]) == orbits and
                xy in data["lock"]["centers_east_north"] and
                obj["no_development_radius_m_inclusive"]/1000 == reg["no_development_radius_km"] ==
                data["lock"]["legacy_disk_km"][data["lock"]["centers_east_north"].index(xy)],
                "旧锁与几何目录不符")
        return 1, orbits, images, points, boxes
    orbit, product, pos = FIELDS[name]
    rows = read_csv(raw)
    for r in rows:
        if orbit:
            orbits.update(map(int, r[orbit].split()))
        if product:
            ids = re.findall(r"M\d{8,10}", r[product])
            require(ids, "影像基号")
            images.update(ids)
        if pos:
            points.append(tuple(float(r[k]) for k in pos.split()))
        if name == "new_region/cameras":
            boxes.append(extent(corners(r)))
        if name == "imagery/manifest":
            boxes.append(extent([(float(r[q+"_longitude_deg"]), float(r[q+"_latitude_deg"]))
                                 for q in ("upper_left", "upper_right", "lower_left", "lower_right")]))
        if name == "independence/lola_tracks" and r["min_lon_e"]:
            points.extend([(float(r[v+"_lon_e"]), float(r[v+"_lat_n"])) for v in ("min", "max")])
    return len(rows), orbits, images, points, boxes


def survey(data):
    main = data["public"]["checked"][0]
    loc = main["xy"]
    lock = data["lock"]
    old_orbit, old_image = set(lock["orbit_exclusions"]), set(lock["observations_both_sides"])
    extra_rows, known, seen, points, boxes = [], set(), set(), [], []
    new_o = set(main["all_query_orbits"]+main["camera_orbits"]+list(main["related_orbits"].values()))
    new_i = set(main["observations"])
    previous, inventory = defaultdict(set), defaultdict(set)
    for name, h, raw in history():
        rows, orbs, obs, coords, rectangles = extract(name, raw, data)
        previous[name] |= orbs
        for k in orbs:
            inventory["orbit", k].add(name)
        for k in obs:
            inventory["observation", k].add(name)
        known.update(orbs)
        seen.update(obs)
        points.extend((name, p) for p in coords)
        boxes.extend((name, box) for box in rectangles)
        extra_rows.append(dict(source=name, blob=h, sha256=digest(raw), rows=rows, orbits=len(orbs),
                               observations=len(obs), centers=len(coords), envelopes=len(rectangles),
                               extra_orbits=join(orbs-old_orbit), extra_images=join(obs-old_image),
                               shared_orbits=join(orbs & new_o), shared_images=join(obs & new_i),
                               nearest_km=min([km(loc, q) for q in coords]+
                                              [arc_box(loc, q)[0] for q in rectangles], default="")))
    legacy = lock["centers_east_north"]
    radii = lock["legacy_disk_km"]
    distances = []
    for a in data["public"]["checked"]:
        p, r = a["xy"], a["km"]
        cams = [m for m in data["cameras"] if int(m["rank"]) == a["rank"]]
        xy = [v for m in cams for v in corners(m)]
        bound = extent(xy)
        w, e, s, n = bound
        inflated = (w-.005, e+.005, s-.005, n+.005)
        query = a.get("west_east_south_north")
        if query:
            require(all(bound[0] <= q <= bound[1] for q in query[:2]) and
                    all(bound[2] <= q <= bound[3] for q in query[2:]), "查询超出粗角点总框")
        sources = set(a["all_query_orbits"]+a["camera_orbits"]+list(a["related_orbits"].values()))
        nearest, near_name = min((km(p, q), n) for n, q in points)
        near_box = min(arc_box(p, b)[0] for _, b in boxes)
        old_gap = min(km(p, q)-r-radius for q, radius in zip(legacy, radii))
        distances.append(dict(rank=a["rank"], site=a["site"], radius_km=r,
                              old_orbits=join(sources & (known | old_orbit)),
                              old_observations=join(set(a["observations"]) & (seen | old_image)),
                              nearest_center_source=near_name, nearest_center_km=nearest,
                              envelope_count=len(boxes), nearest_envelope_km=near_box,
                              old_disk_gap_km=old_gap, disk_to_8deg_gap_km=min(km(p, q)
                              for q in legacy)-r-8*1737.4*3.141592653589793/180,
                              box_to_old_center_km=min(arc_box(q, bound)[0] for q in legacy),
                              query_to_old_center_km=min((arc_box(q, query)[0] for q in legacy), default="")
                              if query else "", coarse_envelope_cap_km=arc_box(p, bound)[1],
                              plus_half_centidegree_cap_km=arc_box(p, inflated)[1],
                              query_cap_km=arc_box(p, query)[1] if query else "",
                              nearest_other_disk_gap_km=min(km(p, other["xy"])-r-other["km"]
                              for other in data["public"]["checked"] if other != a)))
    result = dict(metadata_paths=len(previous), versions=len(extra_rows),
                  prespecified_orbits=len(old_orbit), prespecified_images=len(old_image),
                  extended_orbits=len(known | old_orbit), extended_images=len(seen | old_image),
                  extra_orbits=sorted(known-old_orbit), extra_images=sorted(seen-old_image),
                  lock_only_orbits=sorted(old_orbit-known), lock_only_images=sorted(old_image-seen),
                  images_common=sorted(new_i & (old_image | seen)), orbits_common=sorted(new_o & (old_orbit | known)),
                  coordinate_rows=len(points), envelopes=len(boxes),
                  nearest_position_km=min(km(loc, q) for _, q in points),
                  legacy_distances_km=[km(loc, q) for q in legacy],
                  legacy_disk_gap_km=[km(loc, q)-main["km"]-r for q, r in zip(legacy, radii)])
    labels = []
    for (kind, key), refs in sorted(inventory.items()):
        orbit = kind == "orbit"
        hits = []
        for item in data["public"]["checked"]:
            pool = (item["all_query_orbits"]+item["camera_orbits"]+list(item["related_orbits"].values())
                    if orbit else item["observations"])
            if key in pool:
                hits.append(item["rank"])
        labels.append(dict(kind=kind, identifier=key, listed_at_plan=key in (old_orbit if orbit else old_image),
                           matching_new_ranks=join(hits), sources=join(refs)))
    return extra_rows, distances, result, labels
