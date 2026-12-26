"""Offline E008 reconstruction hand-off. Write once or verify every generated artifact."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import math
from geometry import inside_exclusion, guard, need, write, load, pairs, offsets, LOCK
from select_sites import choose, compatible, windows


def edge_rows(v,points,ns,nx):
    classes = {"same":[], "cross":[]}
    for a,b,d,az,k in pairs(points):
        classes["same" if a.rec==b.rec else "cross"].append((a,b,d,az,k))
    for role,rows in classes.items():
        n = ns if role=="same" else nx
        groups = {(a.rec,b.rec) for a,b,*_ in rows}
        cells = Counter((a.rec,b.rec,k) for a,b,_,_,k in rows)
        bins = Counter((i,j) for i,j,k in cells)
        for a,b,d,az,k in rows:
            denom = 8*n*len(groups)*bins[a.rec,b.rec]*cells[a.rec,b.rec,k]
            yield dict(site=v.key,orbit=v.orbit,kind=role,key_a=a.key,key_b=b.key,delta_record=b.rec-a.rec,
                       distance_m=f"{d:.6f}",az_mod180_deg=f"{az:.6f}",bin15=k,
                       inv_weight=denom,weight=f"{1/denom:.16g}")


def direction(rows):
    if not rows:
        return None
    # Eigenvalues of the unit-direction second moment (trace one).
    vals = [math.radians(2*float(p["az_mod180_deg"])) for p in rows]
    ws = [1/int(p["inv_weight"]) for p in rows]
    total = math.fsum(ws)
    c,s = [math.fsum(w*fn(v) for w,v in zip(ws,vals))/total for fn in (math.cos,math.sin)]
    return dict(edges=len(rows),weight=round(total,12),weak_axis=round(max(0.,1-math.hypot(c,s))/2,7),
                bin15_edges=[sum(p["bin15"]==i for p in rows) for i in range(12)])


def build(data):
    allwin = windows(data)
    selected = choose(allwin)
    centers,points,edges,candidates = [],[],[],[]
    prior,details = [],{}
    for rank,(o,chosen) in enumerate(selected.items(),1):
        w = allwin[o]
        ok = [v for v in w if all(compatible(v,u) for u in prior)]
        for v in w:
            candidates.append(dict(orbit=o,first_record=v.first,frames=v.length,shift_e_m=v.move))
        prior.extend(chosen)
        n = len(chosen)
        nx = sum(v.merit[3]>0 for v in chosen)
        need(nx>0,"no secondary coverage")
        s0,s1 = ok[0].north,ok[-1].north
        for j,v in enumerate(chosen,1):
            fs = v.frames(data)
            pts = v.spots(data)
            need(inside_exclusion(v.lon,v.lat),"center not quarantined")
            need(guard(v.lon,v.lat,87)>0,"incomplete support")
            links = list(edge_rows(v,pts,n,nx))
            edges.extend(links)
            peers = defaultdict(list)
            for e in links:
                peers[e["key_a"],e["kind"]].append(e["key_b"])
                peers[e["key_b"],e["kind"]].append(e["key_a"])
            padding = []
            for p in pts:
                east,north = offsets(v.lon,v.lat,p.lon,p.lat)
                padding.append(85-max(abs(east),abs(north)))
                f = data[o][p.rec]
                points.append(dict(site=v.key,key=p.key,orbit=o,record=p.rec,spot=p.s,utc=f.utc,met=f.met,
                                   tick=f.tick,lon_e_deg=f"{p.lon:.7f}",lat_n_deg=f"{p.lat:.7f}",
                                   east_m=f"{east:.6f}",north_m=f"{north:.6f}",south_m=f"{-north:.6f}",
                                   same_keys="|".join(peers[p.key,"same"]),
                                   cross_keys="|".join(peers[p.key,"cross"])))
            need(min(padding)>=10,"point support")
            lo,hi = [s0+(s1-s0)*k/n for k in (j-1,j)]
            need(lo-1e-7<=v.north<=hi+1e-7,"stratum membership")
            centers.append(dict(site=v.key,orbit=o,stratum=j,strata=n,first_record=v.first,frames=v.length,
                                utc_first=fs[0].utc,utc_last=fs[-1].utc,lon_e_deg=f"{v.lon:.12f}",
                                lat_n_deg=f"{v.lat:.12f}",shift_e_m=v.move,region_e_m=f"{v.east:.4f}",
                                region_n_m=f"{v.north:.4f}",stratum_lo_n_m=f"{lo:.4f}",stratum_hi_n_m=f"{hi:.4f}",
                                rr_grid_margin_m=f"{guard(v.lon,v.lat,85):.5f}",spot_grid_margin_m=f"{min(padding):.5f}",
                                point_count=len(pts),same_multi_frames=v.merit[0],same_edges=v.merit[1],
                                cross_edges=v.merit[-1],same_inv_weight=n*8,cross_inv_weight=nx*8 if v.merit[-1] else "",
                                point_keys="|".join(p.key for p in pts)))
        rows = [p for p in edges if p["orbit"]==o]
        details[o] = dict(order=rank,all_windows=len(w),unblocked=len(ok),
                          before_span_n_m=[round(v.north,3) for v in (w[0],w[-1])],
                          after_span_n_m=[round(v.north,3) for v in (ok[0],ok[-1])],
                          centers=n,secondary_centers=nx,frames=sum(v.length for v in chosen),
                          spots=sum(p["orbit"]==o for p in points),
                          same_multi_frames=sum(v.merit[0] for v in chosen),
                          min_step_n_m=round(min(b.north-a.north for a,b in zip(chosen,chosen[1:])),3),
                          same=direction([r for r in rows if r["kind"]=="same"]),
                          cross=direction([r for r in rows if r["kind"]=="cross"]))
    need(len(centers)<=224 and len(set(p["key"] for p in points))==len(points),"repeated key")
    need(all(compatible(a,b) for a,b in combinations(prior,2)),"overlap")
    need(all(z[t]["weight"]==.125 for z in details.values() for t in ("same","cross")),"weight")
    pool_frames = [f for g in data.values() for f in g.values()]
    orig = Counter(len(f.pts) for f in pool_frames)
    stats = dict(trial=LOCK["trial"],selected_by="plan.md + revision.md",
                 all_frames=len(pool_frames),all_spots=sum(k*n for k,n in orig.items()),
                 all_frames_by_spot_count=dict(sorted(orig.items())),all_windows=len(candidates),
                 centers=len(centers),secondary_centers=sum(a["secondary_centers"] for a in details.values()),
                 frames=sum(v.length for v in prior),spots=len(points),
                 widths_by_frames=dict(sorted(Counter(v.length for v in prior).items())),
                 within_frame_multidirectional=sum(v.merit[0] for v in prior),
                 minimum_square_separation_inf_m=round(min(max(abs(a.east-b.east),abs(a.north-b.north))
                                                        for a,b in combinations(prior,2)),4),
                 minimum_rr_grid_margin_m=min(float(p["rr_grid_margin_m"]) for p in centers),
                 minimum_spot_grid_margin_m=min(float(p["spot_grid_margin_m"]) for p in centers),
                 max_abs_shift_m=max(abs(v.move) for v in prior),
                 same=direction([r for r in edges if r["kind"]=="same"]),
                 cross=direction([r for r in edges if r["kind"]=="cross"]),
                 by_orbit=details)
    return {"centers.csv":centers,"points.csv":points,"edges.csv":edges,
            "candidates.csv":candidates,"summary.json":stats}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    args = parser.parse_args()
    for name,rows in build(load()).items():
        write(name,rows,args.create)
