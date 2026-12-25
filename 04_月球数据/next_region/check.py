"""Check committed metadata and the complete nomination offline, no raw/ or network."""
import csv
import json
from itertools import combinations
from collections import Counter,defaultdict
from screen import HERE,need
from catalog import outside,EXCLUDED,SOURCES
from geometry import configure,guard,margin
from select_sites import Window,compatible
from verify import export,az_verify
from shapely import Polygon


def read(name):
    with (HERE/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check():
    log=json.loads((HERE/"audit.json").read_text("utf8"))
    batch=read("queue")
    booked=read("discovery")
    need(len(booked)==223 and [int(b["rank"]) for b in batch]==
         sorted(int(i["rank"]) for i in booked if i["reason"]=="batch"),"catalog")
    req=read("requests")
    need(sum(int(q["charge"]) for q in req)==log["charged_bytes"]<600_000_000 and
         len(req)==log["requests"] and
         all(float(b["start"])-float(a["end"])>=1.3 for a,b in zip(req,req[1:])),"transport")
    for row in req:
        u=row["url"]
        need(".DAT" not in u.upper() and ".JP2" not in u.upper(),"unexpected source")
        if u.endswith(".IMG"):
            need(row["name"].endswith((".head",".tail")),"CDR")
            if row["saved_sha256"]:
                need(row["status"]=="206" and row["range"].split("/")[0] in
                     ("bytes 0-2047","bytes 2048-5063"),"label range")
    need(log["authorized_rdr"] is False,"RDR gate")
    options=[]
    tracks=read("tracks")
    need(len(log["checked"])<=len(batch),"batch cap")
    for q,site in zip(batch,log["checked"]):
        need(int(q["rank"])==site["rank"] and q["name"]==site["site"],"discovery order")
        if "stop" in site:
            continue
        need(outside(*site["xy"],site["km"]) and not SOURCES.intersection(site["observations"]) and
             not EXCLUDED.intersection(site["camera_orbits"]+site["all_query_orbits"]+
                                       list(site["related_orbits"].values())),"legacy collision")
        for side,s in site["sides"].items():
            group=[t for t in tracks if int(t["rank"])==site["rank"] and t["side"]==side]
            need([int(t["orbit"]) for t in group]==site["all_query_orbits"],"full orbit list")
            passed=[int(t["orbit"]) for t in group if int(t["frames"])>=10 and
                    float(t["north_m"])>=500 and int(t["orbit"]) not in site["camera_orbits"]]
            need(passed==s["eligible"],"orbit selection")
            if s["decision"] in ["exact","all tracks"]:
                need(len(passed)>=8 and len(passed)==len(s["chosen"]),"subset")
                options.append((len(passed)>8,site["rank"],-s["area"],side))
    pick=log["selection"]
    need(bool(options)==bool(pick),"selection")
    if not pick:
        return
    _,rank,_,side=min(options)
    need((rank,side)==(pick["rank"],pick["side"]) and (pick["N"]>8 and len(log["checked"])==len(batch)
         or pick["N"]==8 and log["checked"][-1]["rank"]==rank),"stop rule")
    site,=[i for i in log["checked"] if i["rank"]==rank]
    r=dict(zip(("x","y"),site["xy"]))
    band=site["sides"][side]
    configure(r,band)
    from geometry import plane
    band["inner"]=Polygon([(e/1000,n/1000) for e,n in (plane(*pt) for pt in band["lon_lat"])])
    ws=[]
    for c in read("centers"):
        w=Window(int(c["orbit"]),int(c["first_seq"]),int(c["frames"]),float(c["lon_e"]),float(c["lat_n"]),
                 float(c["east_m"]),float(c["north_m"]),int(c["move_m"]),
                 tuple(int(c[n]) for n in ["multi","closed","triangles","same"])+
                 (0,int(c["cross"])))
        need(c["window"]==w.key and 1<=w.length<=3 and abs(w.move)<=65 and
             plane(w.lon,w.lat)==(w.east,w.north) and guard(w.lon,w.lat,87)>0,"center")
        ws.append(w)
    counts=Counter(w.orbit for w in ws)
    need(sorted(counts)==pick["orbits"]==band["eligible"] and len(counts)==pick["N"] and
         all(12<=n<=28 and band["chosen"][str(o)]==n for o,n in counts.items()),"orbit counts")
    need(all(compatible(a,b) and (a.orbit!=b.orbit or abs(a.north-b.north)>=180)
             for a,b in combinations(ws,2)),"separation")
    by=defaultdict(list)
    ids=set()
    for p in read("spots"):
        o,i,s=map(int,p["local_id"].split("/"))
        orbit,met,tick,slot=map(int,p["clock_key"].split("/"))
        need((o,s)==(orbit,slot) and p["clock_key"] not in ids and
             1<=s<=5 and 0<=tick<2**32,"key")
        ids.add(p["clock_key"])
        by[o,i].append((s,met,tick,p))
    from geometry import Frame,Spot,joinable
    data=defaultdict(dict)
    for (o,i),points in by.items():
        (met,tick,utc),={(m,t,p["utc"]) for s,m,t,p in points}
        pts=tuple(Spot(o,i,s,float(p["lon_e"]),float(p["lat_n"])) for s,m,t,p in points)
        need(all(margin(p.lon,p.lat)>0 for p in pts),"interior")
        data[o][i]=Frame(o,i,met,tick,utc,pts)
    days={o:{f.utc[:10] for f in seq.values()} for o,seq in data.items()}
    need(len({min(s) for s in days.values()})==pick["N"],"shared first date")
    need(all(a.isdisjoint(b) for a,b in combinations(days.values(),2)),"shared dates")
    print("UTC dates",len(set.union(*days.values())),"orbits",len(days))
    for w in ws:
        fs=w.frames(data)
        need(all(joinable(a,b) for a,b in zip(fs,fs[1:])),"frame spacing")
    detail=az_verify(r,band,ws,data)
    need(abs(detail["perimeter_lower_m"]-pick["perimeter_lower_m"])<.0001,"margin")
    _,spots,edges=export(data,ws)
    for c in read("centers"):
        by_class=Counter(e["kind"] for e in edges if e["window"]==c["window"])
        need(all(by_class[k]==int(c[k]) for k in ("same","cross")),"window edge totals")
    text=lambda table:[{k:str(v) for k,v in row.items()} for row in table]
    need(text(spots)==read("spots") and text(edges)==read("edges"),"point and edge rows")
    need(len(ws)==pick["windows"] and len(spots)==pick["spots"] and
         Counter(v["kind"] for v in edges)=={k:pick[k] for k in ("same","cross")},"totals")
    print("OK",pick)


if __name__=="__main__":
    check()
