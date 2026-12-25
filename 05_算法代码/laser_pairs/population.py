"""Bind each beam to exactly one station, prediction tuple and comparison eligibility."""
from collections import Counter
import csv
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = ROOT/"06_实验与结果"
DATA = ROOT/"04_月球数据"
SITE = DATA/"lunokhod_sites"
BASE = ROOT/"local/external/E008"
LOCK = EX/"protocols/E008_sources.json"
PRED = EX/"replication/E008_predictions"
RELEASE = EX/"replication/E008_release"
CHECK = EX/"reviews/R025"
sys.path[:0] = [str(HERE.parent/"double_right_image"),str(DATA),str(HERE.parent/"src")]
import contract as c
from contract import encode, file_digest, sha, require, METHODS
from lunokhod_delivery import prepare, Eligibility
from lunokhod_delivery.registry import ORBIT_IDS

ORBITS = tuple(map(str,ORBIT_IDS))
COLS = ("gs","inverse","joint","stereo","prior","plane")
CONTROLS = COLS[1:]
DOMAINS = ("common_disc","fixed_disc","common_point","fixed_point")


def read(p):
    return json.loads(Path(p).read_bytes())


def csv_rows(p):
    with Path(p).open("r",encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def unique(rows,key):
    out={}
    for r in rows:
        require(r[key] not in out,"duplicate key "+key)
        out[r[key]]=r
    return out


@dataclass(frozen=True)
class Edge:
    kind:str
    a:str
    b:str
    orbit:str
    site:str
    group:str
    i:int
    j:int
    inv:int
    angle:int
    baseline_m:float

    @property
    def mass(self):
        return Fraction(1,self.inv)


@lru_cache(maxsize=1)
def layout():
    reader=prepare()
    sites=csv_rows(SITE/"centers.csv")
    pts=unique(csv_rows(SITE/"points.csv"),"key")
    require(len(unique(sites,"site"))==219 and len(pts)==1266,"roster")
    require(set(pts)=={x.key for x in reader.spots},"beam addresses")
    edges=[]
    for rec,q in zip(csv_rows(SITE/"edges.csv"),reader.plan.edges,strict=True):
        k,a,b=rec["kind"],rec["key_a"],rec["key_b"]
        u,v=pts[a],pts[b]
        require((k,a,b,int(rec["inv_weight"]))==q,"edge keys")
        require(u["site"]==v["site"]==rec["site"] and u["orbit"]==v["orbit"]==rec["orbit"],"edge group")
        frame=u["orbit"]+"/"+u["record"]+"-"+v["record"]
        edges.append(Edge(k,a,b,u["orbit"],u["site"],frame,int(u["spot"]),int(v["spot"]),
                          q.inv_weight,int(rec["bin15"]),float(rec["distance_m"])))
    require(Counter(e.kind for e in edges)=={"same":696,"cross":1883},"design size")
    for k in ("same","cross"):
        for o in ORBITS:
            require(sum(e.mass for e in edges if e.kind==k and e.orbit==o)==Fraction(1,8),"orbit mass")
    return reader,sites,pts,tuple(edges)


def check_vector(values,ok):
    require(type(ok) is bool and type(values) is list and len(values)==len(METHODS),"arity")
    for t in values:
        require((type(t) in (float,int) and isfinite(t)) if ok else t is None,"asymmetric missingness")


def collect(rows):
    reader,sites,pts,edges=layout()
    require(len(rows)==219,"all sites")
    views={d:{m:{} for m in METHODS} for d in DOMAINS}
    reasons={}
    states={}
    for index,(r,site) in enumerate(zip(rows,sites,strict=True),1):
        s=r["binding"]["position"]
        keys=site["point_keys"].split("|")
        require(s["key"]==f"{index:03d}" and s["site"]==site["site"] and
                s["orbit"]==int(site["orbit"]) and s["point_keys"]==keys and
                s["frames"]==int(site["frames"]) and s["same_edges"]==int(site["same_edges"]),"site keys")
        require(abs(s["lon_E"]-float(site["lon_e_deg"]))<1e-9 and
                abs(s["lat_N"]-float(site["lat_n_deg"]))<1e-9,"center coordinate")
        expected={(e.a,e.b,e.inv,e.angle) for e in edges if e.site==s["site"] and e.kind=="same"}
        got=[(x["key_a"],x["key_b"],x["inv_weight"],x["bin15"]) for x in r["same_edges"]]
        require(len(got)==len(expected) and set(got)==expected,"same-frame edges")
        state=r["result"]["status"]
        require(isinstance(state,str) and state,"solver state")
        states[s["site"]]=state
        for k,p in zip(keys,r["spots"],strict=True):
            ref=pts[k]
            require(k==p["key"] and k not in reasons and ref["site"]==s["site"]
                    and (p["record"],p["spot"])==(int(ref["record"]),int(ref["spot"])),"single assignment")
            require(abs(p["lon_E"]-float(ref["lon_e_deg"]))<1e-9 and
                    abs(p["lat_N"]-float(ref["lat_n_deg"]))<1e-9,"spot coordinate")
            for domain in DOMAINS:
                mask,query=domain.split("_")
                ok=p[mask][query+"_full"]
                z=p[mask][query+"_m"]
                check_vector(z,ok)
                require(not ok or state=="ok","invalid delivery")
                if query=="disc":
                    require(not ok or p[mask]["point_full"],"point missing under complete disk")
                if mask=="common":
                    require(not ok or p["fixed"][query+"_full"],"common without fixed")
                for m,v in zip(METHODS,z,strict=True):
                    views[domain][m][k]=v
            # Obtain a reference only where at least one predeclared estimator can use it.
            reasons[k]=(("prediction_missing",) if state!="ok" else
                        () if p["fixed"]["point_full"] else ("support_incomplete",))
    require(set(reasons)==set(pts),"key coverage")
    flags=tuple(Eligibility(p.key,p.site,reasons[p.key]) for p in reader.spots)
    return views,flags,states


def relative(results):
    """One additive gauge per station. Never export raw radii or absolute heights."""
    if results.stop:
        raise ValueError("delivery halted: "+results.stop)
    reader,_,pts,_=layout()
    anchors={}
    output=[]
    for r,p in zip(results.points,reader.spots,strict=True):
        require((r.site,r.key)==(p.site,p.key),"source point identity")
        if r.flags:
            require(r.height_mm is None,"ineligible value")
            dz=None
        else:
            require(type(r.height_mm) is int,"non-integer measurement")
            dz=r.height_mm-anchors.setdefault(r.site,r.height_mm)
        output.append(dict(key=r.key,relative_mm=dz,flags=list(r.flags)))
    reduced=unique(output,"key")
    require(len(reduced)==len(pts),"reference count")
    for r in results.edges:
        a,b=[reduced[k]["relative_mm"] for k in (r.edge.a,r.edge.b)]
        require(r.delta_mm==(None if None in (a,b) else b-a),"edge not gauge invariant")
    return output


def check_reference(flags,rows):
    reader,_,_,_=layout()
    centers=set()
    output={}
    for p,f,r in zip(reader.spots,flags,rows,strict=True):
        require(set(r)=={"key","relative_mm","flags"} and p.key==r["key"]==f.key and f.site==p.site,
                "reference binding")
        v=r["relative_mm"]
        issues=tuple(r["flags"])
        if f.flags:
            require(f.flags==issues,"eligibility")
        else:
            require(issues in ((),("radius_missing",),("radius_nonpositive",)),"unexpected diagnostic")
        require(v is None if issues else type(v) is int and abs(v)<2**31,"relative height")
        if v is not None and p.site not in centers:
            require(v==0,"reference gauge")
            centers.add(p.site)
        output[p.key]=None if v is None else v/1000.
    return output
