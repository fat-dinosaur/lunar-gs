"""Full-side, full-track E014 gate. No tuning or swapping tracks."""
import math
from collections import defaultdict
from itertools import combinations
from screen import need,save
from catalog import queue
from geometry import configure, Spot, Frame, margin
from select_sites import windows,stratify,compatible
from prelim import capture


def frames(qualified):
    data={}
    days=set()
    for o,pts in qualified.items():
        by=defaultdict(list)
        for p in pts:
            frac=float(p["sub"])*2**32
            tick=round(frac)
            need(0<=tick<2**32 and abs(frac-tick)<.215,"tick")
            by[int(p["met"]),tick].append(p)
        orbit={}
        last=""
        for i,((met,tick),ps) in enumerate(sorted(by.items()),1):
            utc,={v["utc"] for v in ps}
            need(utc>last and len(ps)<=5,"time order")
            last=utc
            points=tuple(Spot(o,i,int(v["spot"]),float(v["lon"]),float(v["lat"]))
                         for v in sorted(ps,key=lambda v:int(v["spot"])))
            need(len({p.s for p in points})==len(ps) and
                 all(1<=p.s<=5 and margin(p.lon,p.lat)>0 for p in points),"key/position")
            orbit[i]=Frame(o,i,met,tick,utc,points)
        data[o]=orbit
        days.add(orbit[1].utc[:10])
    need(len(days)==len(data),"shared day")
    return data


def test_side(r,band,pool,info):
    if len(pool)<8:
        info["decision"]="fewer than 8"
        return
    configure(r,band)
    data=frames(pool)
    choices=windows(data)
    cap={}
    for o,ws in choices.items():
        n=0
        end=-math.inf
        for v in ws:
            if v.north-end>=180:
                n+=1
                end=v.north
        cap[str(o)]=dict(windows=len(ws),max_north=n,cross=sum(w.merit[5]>0 for w in ws))
    info["capacity"]=cap
    if any(v["max_north"]<12 or not v["cross"] for v in cap.values()):
        info["decision"]="insufficient north spacing or no cross frame edge"
        return
    blocked=[]
    info["chosen"]={}
    for o in sorted(choices,key=lambda t:(len(choices[t]),t)):
        try:
            ws=stratify(choices[o],blocked)
        except ValueError:
            info["decision"]=f"orbit {o} cannot achieve 12 strata"
            return
        info["chosen"][str(o)]=len(ws)
        if not any(w.merit[5] for w in ws):
            info["decision"]=f"orbit {o} lacks cross edges in selected windows"
            return
        blocked.extend(ws)
    need(all(compatible(a,b) for a,b in combinations(blocked,2)),"conflict")
    ids=[(w.orbit,f.rec) for w in blocked for f in w.frames(data)]
    need(len(set(ids))==len(ids),"shared frames")
    info["decision"]="exact" if len(pool)==8 else "all tracks"
    return data,blocked

def campaign(online=False,create=False):
    from verify import az_verify,export
    from screen import HERE,RAW
    from transport import history,digest,CAP
    audit=[]
    cameras=[]
    tracks=[]
    pick=None
    for r in queue():
        log,cams,rows,candidates=capture(r,online)
        audit.append(log)
        cameras.extend(dict(rank=r["rank"],**c) for c in cams)
        tracks.extend(rows)
        for s,(band,pool) in candidates.items():
            info=log["sides"][s]
            if pick and pick[0]["mode"]=="exact":
                info["decision"]="not tested after first exact"
                continue
            try:
                result=test_side(r,band,pool,info)
                if result is not None:
                    data,ws=result
                    detail=az_verify(r,band,ws,data)
                    tables=export(data,ws)
                    mode=info["decision"]
                    if pick is None or mode=="exact":
                        pick=(dict(site=r["name"],rank=r["rank"],side=s,mode=mode,
                                   orbits=sorted(pool),N=len(pool),windows=len(ws),spots=len(tables[1]),
                                   same=sum(w.merit[3] for w in ws),cross=sum(w.merit[5] for w in ws),
                                   **detail),tables)
            except ValueError as ex:
                info["decision"]="failed "+str(ex)
            print(s,info["decision"],flush=True)
        if pick and pick[0]["mode"]=="exact":
            break
    chosen=pick[0] if pick else None
    print("Selection",chosen,flush=True)
    if online:
        return
    logs=history()
    need(all(b["start"]-a["end"]>=1.3 for a,b in zip(logs,logs[1:])),"rate")
    charged=sum(v["charge"] for v in logs)
    need(charged<CAP,"limit")
    last={v["name"]:v for v in logs if "digest" in v}
    for k,rec in last.items():
        need(digest((RAW/k).read_bytes())==rec["digest"],"metadata snapshot")
    for site in audit:
        site["overlap_related_query"]=sorted(set(site["related_orbits"].values()) &
                                              set(site["all_query_orbits"]))
    summary=dict(authorized_rdr=False,selection=chosen,checked=audit,requests=len(logs),
                 charged_bytes=charged,minimum_delay_s=round(min(b["start"]-a["end"]
                 for a,b in zip(logs,logs[1:])),4))
    save("audit.json",summary,create)
    save("cameras.csv",cameras,create)
    if tracks:
        save("tracks.csv",tracks,create)
    if pick:
        for filename,table in zip(("centers.csv","spots.csv","edges.csv"),pick[1]):
            save(filename,table,create)
    save("requests.csv",[dict(name=q["name"],url=q["url"],range=q.get("range",""),
                              status=q["status"],issue=q.get("issue",""),charge=q["charge"],
                              start=q["start"],end=q["end"],saved_sha256=q.get("digest",""))
                         for q in logs],create)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument("--online",action="store_true")
    g.add_argument("--create",action="store_true")
    campaign(**vars(p.parse_args()))
