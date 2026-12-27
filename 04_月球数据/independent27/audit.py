"""Offline geometry replay. --online verifies the entire search and 28 public labels."""
import argparse
from math import atan2, cos, degrees, dist, hypot, radians, tan
import json
from types import SimpleNamespace

from evidence import (INDEX, INDEX_SHA, NAIF, check_coverage, kernel_labels,
                      kernel_row, paths, product, public_metadata, verify_pairs)
from screen import (CAT, EARLY, HERE, K, LATE, MARGIN, SHA, Obs, check, dbf, digest,
                    excluded, footprint, frame, geometry, read_csv, search, sphere)

SITES = ("primary","reserve")
HISTORY = ("eimmart_region/exclusion.json","next_region/queue.csv",
           "new_region/cameras.csv","next_region/cameras.csv")


def normalized_hash(path):
    return digest(path.read_bytes().replace(b"\r\n",b"\n"))


def identity_from_catalog(rows):
    # Only the historical exclusions, never altimetry samples.
    _,roots,_ = excluded([])
    related = {}
    for r in rows:
        key = r["IMAGE_NAME"]
        if key[:-1] in roots:
            rc = {"orbit":int(r["ORBIT_NUM"])}
            if key[:-1] in ("M1219519606","M1219526641"):
                rc.update(ctr=[float(r["CENTER_LON"]),float(r["CENTER_LAT"])])
            related[key] = rc
    return related


def check_lines(group,w):
    # Independent analytic support check. Positive distances are inside each edge.
    local,_ = frame(w["projection_origin"])
    out = []
    for s in group:
        poly = [local(p) for p in s.pts]
        c = tuple(sum(dim)/4 for dim in zip(*poly))
        minimum = float("inf")
        for a,b in zip(poly,poly[1:]+poly[:1]):
            def signed(v):
                return ((b[0]-a[0])*(v[1]-a[1])-(b[1]-a[1])*(v[0]-a[0]))/dist(a,b)
            sign = 1 if signed(c)>0 else -1
            minimum = min(minimum,*(sign*signed(local(v)) for v in w["rectangle"]))
        check(minimum>=MARGIN-1e-8,"rectangle over edge")
        out.append(minimum*1000)
    check(abs(min(out)-1000*w["clearance_km"])<1.e-5,"edge check")
    return out


def details(group,legacy):
    centers,roots,orbits = legacy
    a,b,c,d = group
    check(all(s.usable() and s.root not in roots and s.orbit not in orbits
              for s in group),"guard")
    check(EARLY<=a.row["START_TIME"][:10] and d.row["START_TIME"][:10]<=LATE and
          (c.time-b.time).total_seconds()>=180*86400 and a.side!=c.side,"dates/channel")
    w = footprint(group)
    check(w is not None,"joint rectangle")
    center = w["center"]
    near,pt = min((sphere(center,p),p) for p in centers)
    check(near>300+w["reserve_km"],"site collision")
    clear = check_lines(group,w)
    # Conditional stress budget, not an empirical guarantee. Plane-coordinate units.
    delta = 1000*.005*K*hypot(1,cos(radians(w["projection_origin"][1])))
    eroded = [m-delta-100-64*s.px for m,s in zip(clear,group)]
    where = [h/tan(radians(float(s.row["EMISSN_ANG"]))) for h,s in zip(eroded,group)]
    pairs = []
    for x,y in ((a,b),(c,d)):
        g = geometry(x,y)
        check(x.side==y.side and 1<=y.orbit-x.orbit<=4 and 0<g["elapsed_hr"]<=10 and
              all(x.row[k]==y.row[k] for k in ("ASCORDESC","FLIGHT_DIR","SUN_DIRECT"))
              and g["sun_deg"]<=5 and 15<=g["theta_deg"]<=45,"pair")
        g.update(worst_height_m_if_half_pixel_each=.5*(x.px+y.px)/g["baseline_ratio"],
                 nominal_px_for_5m=5/g["sensitivity_m_px"],
                 phase_diff_deg=abs(float(x.row["PHASE_ANG"])-float(y.row["PHASE_ANG"])))
        pairs.append(g)
    (u,v),(x,y) = (p["gradient"] for p in pairs)
    angle = degrees(atan2(abs(u*y-v*x),abs(u*x+v*y)))
    return dict(**w,orbits=[s.orbit for s in group],gap_days=(c.time-b.time).total_seconds()/86400,
                pairs=pairs,acute_axis_deg=angle,nearest_old=pt,nearest_km=near,
                remaining_after_300_and_disk_km=near-300-w["reserve_km"],edge_margin_m=clear,
                conditional_rounding_m=delta,conditional_remaining_m=eroded,
                conditional_height_radius_m=min(where),
                conditional_clearance_with_1km_height_m=min(h-1000*tan(radians(float(s.row["EMISSN_ANG"])))
                                                           for h,s in zip(eroded,group)))


def replay(rows,products,kernels,identity):
    verify_pairs(products,rows)
    check_coverage(kernels,products)
    old = [SimpleNamespace(root=k[:-1],orbit=v["orbit"],ctr=tuple(v.get("ctr",())))
           for k,v in identity.items()]
    legacy = excluded(old)
    results = {}
    for site,block in zip(SITES,(rows[:4],rows[4:])):
        results[site] = details(list(map(Obs,block)),legacy)
    main,backup = results.values()
    gap = sphere(main["center"],backup["center"])
    check(gap>300+main["reserve_km"]+backup["reserve_km"],"primary/reserve collision")
    return dict(sites=results,mutual_km=gap,
                exclusions=dict(zip(("centers","roots","orbits"),map(len,legacy))),
                optical_sources=len(set(p["source_id"] for p in products)),
                metadata_bytes=3637672+563625+sum(int(p["xml_bytes"]) for p in products)
                               +sum(int(p["label_bytes"]) for p in kernels))


def rounded(tree):
    if isinstance(tree,dict):
        return {k:rounded(t) for k,t in tree.items()}
    if isinstance(tree,(tuple,list)):
        return list(map(rounded,tree))
    return round(tree,7) if isinstance(tree,float) else tree


def full(raw):
    rows = list(dbf(raw))
    counts,rank = search(rows)
    mapping = {r["IMAGE_NAME"]:r for r in rows}
    check(len(mapping)==len(rows),"duplicate observation")
    selected = [mapping[k] for group in rank[:2] for k in group["ids"]]
    return selected,dict(counts=counts,exclusion_lookup=identity_from_catalog(rows),
                         top10=[dict(ids=r["ids"],score_m_px=r["sensitivity"],
                                     core_km2=r["core_km2"]) for r in rank[:10]])


def verify_online(rows,products,kernels):
    observed = []
    for row in rows:
        for letter in "EC":
            data = public_metadata(paths(row,letter)[2])
            observed.append(product(row,letter,data))
    check(observed==products,"product labels changed")
    index = public_metadata(INDEX)
    new = [kernel_row(day,kind,md5,path,public_metadata(NAIF+path))
           for day,kind,md5,path in kernel_labels(index,observed)]
    check(new==kernels,"SPICE labels changed")


def main():
    opts = argparse.ArgumentParser(description=__doc__)
    flags = opts.add_mutually_exclusive_group()
    flags.add_argument("--headers",action="store_true",help="verify PDS3 headers only via exact ranges")
    flags.add_argument("--online",action="store_true",help="public catalogue and labels, no image data")
    flags.add_argument("--catalog",type=str,help="exact PDS optical archive ZIP for offline full ranking")
    args = opts.parse_args()
    record = json.loads((HERE/"audit.json").read_text("utf8"))
    check(record["catalog"]==[CAT,SHA] and record["index"]==[INDEX,INDEX_SHA],"archives")
    for name,sha in record["files_lf_sha256"].items():
        check(normalized_hash(HERE.parent/name)==sha,"changed "+name)
    rows,products,kernels = (read_csv(HERE/(key+".csv")) for key in ("observations","products","kernels"))
    r = replay(rows,products,kernels,record["search"]["exclusion_lookup"])
    check(rounded(r)==record["audit"],"geometry mismatch")
    for name,w in r["sites"].items():
        print(name,"%.7f %.7f"%w["center"],"area=%.4f km2 edge=%.3f m"%(w["core_km2"],min(w["edge_margin_m"])))
    headers = read_csv(HERE/"headers.csv")
    check(len(headers)==16 and all(h["pid"]==p["pid"] and h["file_bytes"]==p["file_bytes"] and
          (h["header_bytes"],h["label_records"],h["image_record"])==("5064","1","2")
          for h,p in zip(headers,products)),"header summary")
    if args.headers:
        from attached import read_headers
        check(read_headers(rows,products)==headers,"attached header mismatch")
        print("16 attached PDS3 labels PASS")
    if args.catalog or args.online:
        if args.online:
            raw = public_metadata(CAT)
        else:
            from pathlib import Path
            archive = Path(args.catalog)
            check(archive.stat().st_size==3637672,"catalogue size")
            raw = archive.read_bytes()
        src,ranking = full(raw)
        check(src==rows and rounded(ranking)==record["search"],"selection mismatch")
        print("catalogue PASS",ranking["counts"])
    if args.online:
        verify_online(rows,products,kernels)
        print("PDS and NAIF labels PASS")
    print("metadata replay PASS, no pixels or binary kernels")


if __name__=="__main__":
    main()
