"""Offline, file-free projection helpers for an authorized source custodian.

Only the holder may supply the already registered public PDS metadata bytes.
The E020 RDR worktree neither locates nor opens third-party caches.
"""
from decimal import Decimal
from io import StringIO
from collections import defaultdict
import csv

from identity import GEO, ORBIT, GDS_SHA, C, P, attach, csv_bytes, digest, js, need, nomination, table


def _flags(spots,rows):
    targets = {}
    for r in spots:
        _,m,t,i = map(int,r["clock_key"].split("/"))
        need((m,t,i) not in targets,"ambiguous clock")
        targets[m,t,i]=r
    times = {k[0] for k in targets}
    found = {}
    for r in rows:
        if int(r["met"]) not in times:
            continue
        scaled = Decimal(r["sub"])*C.HZ
        tick = round(scaled)
        target = targets.get((int(r["met"]),tick,int(r["spot"])))
        if target is None:
            continue
        key=target["clock_key"]
        need(abs(tick-scaled)<Decimal("0.215") and key not in found and target["utc"]==r["utc"]
             and C.e7(target["lon_e"])==C.e7(r["lon"]) and C.e7(target["lat_n"])==C.e7(r["lat"]),
             "GDS mismatch")
        found[key]=dict(clock_key=key,flag=r["flag"],off=r["off"])
    need(len(found)==len(spots),"partial GDS")
    return [found[r["clock_key"]] for r in spots]


def gds_projection(raw):
    """Input the already isolated eight-column GDS text, never a mixed product."""
    need(type(raw) is bytes and digest(raw)==GDS_SHA,"projection digest")
    rows=table(raw)
    need(len(rows)==53119 and list(rows[0])=="utc lon lat flag spot met sub off".split(),"GDS contract")
    spots,centers,source=nomination()
    flags=_flags(spots,rows)
    attach(spots,centers,flags)
    result=csv_bytes(flags)
    lock=dict(commit=GEO,geometry_sha256=digest(source["geometry.json"]),
              source_sha256=GDS_SHA,keys_sha256_lf=digest("".join(x["clock_key"]+"\n" for x in spots).encode()),
              rows=len(flags),output_sha256=digest(result))
    return {"clock_flags.csv":result,"clock_proof.json":js(lock)}


def index_projection(raw):
    """Complete pinned PDS text index to 13 product locators. No RDR or image."""
    P.pin(P.INDEX,raw)
    spots,_,source=nomination()
    times=defaultdict(list)
    for s in spots:
        times[int(s["clock_key"].split("/")[0])].append(P.utc(s["utc"]))
    bounds={o:(min(times[o]),max(times[o])) for o in ORBIT}
    products={}
    for row in csv.reader(StringIO(raw.decode("ascii"))):
        path=row[1].strip()
        if "/LOLA_RDR/" not in path:
            continue
        a,b=row[9].strip(),row[10].strip()
        start,stop=P.utc(a),P.utc(b)
        for o,(first,last) in bounds.items():
            if start<=first<=last<=stop:
                need(o not in products and path.endswith((".DAT",".LBL")),"not unique")
                p=P.Product(o,path[:-4].lower(),start,stop)
                products[o]=dict(orbit=o,label_url=p.url("lbl"),start=a,stop=b)
    need(set(products)==set(ORBIT) and len({v["label_url"] for v in products.values()})==13,
         "product coverage")
    result=csv_bytes([products[o] for o in ORBIT])
    lock=dict(commit=GEO,geometry_sha256=digest(source["geometry.json"]),source_url=P.INDEX,
              source_bytes=len(raw),source_sha256=digest(raw),rows=13,output_sha256=digest(result))
    return {"locators.csv":result,"index_proof.json":js(lock)}
