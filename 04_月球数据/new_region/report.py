"""Recompute pre-registered site rankings and per-orbit tables without network."""
import argparse
import csv
import hashlib

import math
from pathlib import Path
import re

import numpy as np
from shapely import contains_xy, Point, box
from screen import HERE, RAW, need, save, discover, dbf, dist, K
from scenes import camera_pair, geometry, CORNERS
from gds import bounds, check_schema
from tracks import catalog, passes, preliminary, en
from quality import check, key, window, BASE, spot_labels


def verify(g, idx, r):
    """Prove PDS quality and horizontal consistency, and record the exact packet windows."""
    audit = []
    good = {}
    for orbit in sorted({o for o,*_ in preliminary(r,g)}):
        data = g[orbit]
        info = idx[2][orbit]
        stem, start, end = window(data,info)
        m = check(orbit, data, info, False)
        need(len(m)==len(data), "incomplete join")
        rows = []
        tdc = low = 0
        for p in data:
            a = m[key(p)]
            flag = int(a["flag"])
            angle = math.degrees(int(a["off_u16"])/20000)
            need(int(a["lon_e7"])%3600000000==round(float(p["lon"])*1e7)
                 and int(a["lat_e7"])==round(float(p["lat"])*1e7), "position")
            need(abs(angle-float(p["off"]))<=.000501, "angle")
            low += bool(flag & 255)
            tdc += bool(flag & 1024)
            if not (flag & 0x4ff) and int(p["flag"])==0 and angle<=2:
                rows.append(dict(p, record=int(a["record"]), angle=angle))
        need(rows,"no good metadata")
        good[orbit] = rows
        digest = hashlib.sha256((RAW/f"rdr_{orbit}.xy").read_bytes()).hexdigest()
        audit.append(dict(site=r["name"], orbit=orbit, product=stem.split("/")[-1].upper(),
                          url=BASE+stem+".dat", first_byte=start*256, last_byte=end*256-1,
                          joined=len(data), reject_low=low, reject_tdc=tdc, keep=len(rows),
                          projected_sha256=digest))
    return good, audit


def summary(r, side, b, good):
    inn = b["inner"]
    w,n,e,s = b["rect_wnes"]
    u = K*math.cos(math.radians(r["y"]))
    rect = box((w-r["x"])*u,(s-r["y"])*K,(e-r["x"])*u,(n-r["y"])*K)
    need(inn.buffer(1e-8).covers(rect), "inscribed rectangle")
    need(min(b["guaranteed_xy_km"])>=1 and max(b["guaranteed_xy_km"])>=5,"too small")
    rows = []
    # Count passes with at least one frame in each fixed, non-overlapping northing kilometre.
    bins = {}
    for o, data in sorted(good.items()):
        x,y = en(r,data)
        inside = contains_xy(inn,x,y)
        if not inside.any():
            continue
        pts = [p for ok,p in zip(inside,data) if ok]
        x,y=x[inside],y[inside]
        records = sorted(set(p["record"] for p in pts))
        if len(records)<10 or np.ptp(y)<.5:
            continue
        for j in set(math.floor(z) for z in y):
            bins[j] = bins.get(j,0)+1
        start, stop = min(p["utc"] for p in pts), max(p["utc"] for p in pts)
        ya = min(pts,key=lambda p:p["utc"])
        yb = max(pts,key=lambda p:p["utc"])
        direction = "A" if float(ya["lat"])<float(yb["lat"]) else "D"
        padding = inn.boundary
        # Nominal distance to the inset polygon. The original proxy leaves 600 m extra.
        dmin = min(padding.distance(Point(a,t)) for a,t in zip(x,y))
        rows.append(dict(site=r["name"], side=side, orbit=o, node=direction, utc_first=start,
                         utc_last=stop, rec_first=min(records), rec_last=max(records), frames=len(records),
                         spots=len(pts), rect_frames=len({p["record"] for ok,p in
                                                        zip(contains_xy(rect,x,y),pts) if ok}),
                         east_min_km=round(float(min(x)),4),east_max_km=round(float(max(x)),4),
                         east_span_km=round(float(np.ptp(x)),4),
                         north_min_km=round(float(min(y)),4),north_max_km=round(float(max(y)),4),
                         north_span_km=round(float(np.ptp(y)),4),
                         largest_ns_gap_m=round(float(np.max(np.diff(np.sort(y))))*1e3,2),
                         min_inset_margin_m=round(dmin*1000,2),
                         off_min_deg=round(min(p["angle"] for p in pts),6),
                         off_max_deg=round(max(p["angle"] for p in pts),6)))
    need(len(set(a["utc_first"][:10] for a in rows))==len(rows), "same day")
    result = {k:v for k,v in b.items() if k!="inner"}
    result.update(orbits=[p["orbit"] for p in rows], dates=len(rows), frames=sum(p["frames"] for p in rows),
                  spots=sum(p["spots"] for p in rows), max_tracks_in_1km_ns_bin=max(bins.values()),
                  ns_bins_ge3=sum(j>=3 for j in bins.values()), ns_bins_ge4=sum(j>=4 for j in bins.values()))
    return rows, result


def sensitivity(r, inner, good):
    # Fixed inward stress tests only. Never feed results back to the selection or move the centre.
    for dx in (0, .2, .5, 1.):
        shape = inner.buffer(-dx,join_style="mitre") if dx else inner
        bins = {}
        orbits = []
        for o, data in sorted(good.items()):
            x,y = en(r,data)
            inside = contains_xy(shape,x,y)
            pts = [p for ok,p in zip(inside,data) if ok]
            if len({p["record"] for p in pts})<10 or np.ptp(y[inside])<.5:
                continue
            orbits.append(o)
            x,y=x[inside],y[inside]
            for j in np.unique(np.floor(y)):
                bins.setdefault(j,[]).append(float(np.median(x[np.floor(y)==j])))
        spread = [max(v)-min(v) for v in bins.values() if len(v)>=3]
        med = round(float(np.median(spread)),3) if spread else None
        print(r["name"],"extra inset km", dx, "tracks",len(orbits),"3+ bins",len(spread),
              "median E-W separation km",med)


def region(r, rank, idx, nearby):
    cams = camera_pair(r)
    shapes = geometry(r,cams)
    side = max(shapes,key=lambda t:shapes[t]["area"])
    g = passes(r,rank,idx)
    check_schema((RAW/f"points{rank}.lbl").read_bytes())
    good, audit = verify(g,idx,r)
    sensitivity(r,shapes[side]["inner"],good)
    results = {}
    track_table = []
    for name, b in shapes.items():
        records, result = summary(r,name,b,good)
        results[name] = result
        track_table.extend(records)
    need(len(results[side]["orbits"])>=3, "too few orbits")
    for orbit in [min(results[side]["orbits"]),max(results[side]["orbits"])]:
        spot_labels(orbit,idx[2][orbit],False)
    need({a["orbit"] for a in track_table}==set(good), "side coverage")
    need(not set(good).intersection({p["orbit"] for p in cams}),"NAC dependency")
    # Conservative exclusion disk around *all* corners, not around sampled spots.
    # Upper bound path via change of latitude then longitude at most K km per degree.
    extra = max((abs(p[k+"_N"]-r["y"])+abs(p[k+"_E"]-r["x"]))*K for k in CORNERS for p in cams)
    extras = []
    for pid in r["near"].split("|"):
        a = nearby[pid]
        extras.append(dict(pid=pid, image1=a["Image1"], image2=a["Image2"],
                            year_doy=[re.search(r"/(\d{7})/NAC/",a[k])[1] for k in ("Im1LE_URL","Im2LE_URL")],
                            east=float(a["centlon"]), north=float(a["centlat"])))
    info = dict(discovery_rank=rank, dtm="NAC_DTM_"+r["name"], ifpasp=r["ifpasp"],tier=r["tier"],
                score=r["score"], catalog_area_km2=r["km2"], convergence_deg=r["angle"],
                other_epoch_catalog_only=extras,
                center_lon_lat=[r["x"],r["y"]], gds_wesn=bounds(r), gds_rows=sum(map(len,g.values())),
                gds_metadata_sha256=hashlib.sha256((RAW/f"points{rank}.xy").read_bytes()).hexdigest(),
                gds_all_orbits=sorted(g), no_development_radius_km=math.ceil(extra+50),
                nac_orbits=sorted({m["orbit"] for m in cams}), preferred=side,
                cdr_ids=[m["pid"] for m in cams if m["pid"][-2]==side[0]], bands=results)
    return info, cams, track_table, audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("transfer", type=Path)
    p.add_argument("altimetry", type=Path)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    with (HERE/"sources.csv").open(encoding="utf8") as f:
        for a in csv.DictReader(f):
            data = (getattr(args,a["cache"])/a["file"]).read_bytes()
            need(hashlib.sha256(data).hexdigest()==a["sha256"], "source snapshot: "+a["file"])
    idx = catalog(args.altimetry)
    candidates = discover(args.transfer)
    nearby = {a["Name"]:a for a in dbf(args.transfer,"NAC_IFPASP_DEMS")}
    rows = [region(r,i,idx,nearby) for i,r in enumerate(candidates[:2],1)]
    def score(row):
        v = row[0]
        b = v["bands"][v["preferred"]]
        return -min(len(b["orbits"]),8), -b["area"], v["discovery_rank"]
    rows.sort(key=score)
    a,b = [r[0] for r in rows]
    separation = dist(*a["center_lon_lat"], *b["center_lon_lat"])*K
    need(separation>max(100,a["no_development_radius_km"]+b["no_development_radius_km"]), "overlap")
    need(set(a["gds_all_orbits"]).isdisjoint(b["gds_all_orbits"]), "shared orbit")
    for role, (r, cams, tracks, audit) in zip(("primary","backup"),rows):
        r["role"] = role
        print(role, r["dtm"], r["preferred"], r["no_development_radius_km"], sum(a["joined"] for a in audit))
        for name, band in r["bands"].items():
            print(name, band["orbits"], band["frames"], band["spots"], band["ns_bins_ge3"],
                  band["ns_bins_ge4"], band["max_tracks_in_1km_ns_bin"])
    save("regions.json",dict(radius_km=1737.4, separation_km=separation, sites=[a,b]),args.create)
    for k,name in enumerate(("cameras.csv","tracks.csv","checks.csv"),1):
        save(name,[a for row in rows for a in row[k]],args.create)


if __name__ == "__main__":
    main()
