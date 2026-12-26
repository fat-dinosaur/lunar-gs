"""E020. Validate caller-pinned public metadata in memory, with no lookups or packet access."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from math import degrees
import re
from typing import NamedTuple

GEOMETRY = "b7c22a4f4682b3cec7603544239b3305ad25b180"
HORIZONTAL = {
    "spots.csv":"a244f99296a0fb6f1d729201419d725e36a215158b52bdaa08ebb044e27093cd",
    "edges.csv":"fe33ea86a1cff78953f6080ab89c4e39379ca5eba420d49935c824535f43d414",
}
CUSTODY_COMMIT = "5954b7021d2d39a39b1c01fee380a2941a0a0131"
CUSTODY = {
    "matches.csv":"2b5bd036c51a0b72f5a118675cd73c6c66588c7164533a04e223d1d0bc0c91cb",
    "archive.csv":"3525e6dd24363465d90bdc2e975d3dd69ef41c0d5754eeef71c7c0f314ad7561",
}
ORBIT = (1168,1863,2038,3081,4124,4992,6730,7601,7773,8296,8468,8991,9686)
HEADERS = {
    "spots.csv":"window,local_id,clock_key,utc,lon_e,lat_n",
    "matches.csv":"key,window,local_id,clock_key,orbit,record,spot,record_in_window_0,flag_u32,off_u16",
    "archive.csv":"window,file,orbit,product,first_record,last_record,byte_start,byte_end,nbytes,sha256",
    "edges.csv":"kind,window,a,b,distance_m,azimuth_mod180,bin15,weight_denominator",
}
HZ = 1<<32


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def unsigned(text):
    need(re.fullmatch(r"0|[1-9][0-9]{0,11}",text),"integer")
    return int(text)


def angle(text):
    need(re.fullmatch(r"-?[0-9]{1,3}(\.[0-9]{1,12})?",text),"decimal_angle")
    x=Fraction(text)*10**7
    need(x.denominator==1,"angle_precision")
    return x.numerator


class Point(NamedTuple):
    window: str
    local_id: str
    base: int
    slot: int
    met: int
    tick: int
    lon: int
    lat: int
    flag: int
    angle: int


@dataclass(frozen=True,slots=True)
class Registry:
    windows: tuple
    points: tuple
    edges: tuple
    custody_commit: str

    def extract(self,packets,eligible):
        from .delivery import extract
        return extract(packets,eligible,registry=self)


def expected_prereg():
    """Return a fresh copy of the public identity contract. This is not a grant."""
    return dict(trial="E020",site="EIMMARTA",side="RR",geometry_commit=GEOMETRY,
                custody_commit=CUSTODY_COMMIT,sha256_lf=HORIZONTAL|CUSTODY)


def authenticate(proof,tables):
    need(type(proof) is dict and set(proof)==
         {"trial","site","side","geometry_commit","custody_commit","sha256_lf"},"prereg_shape")
    need(all(type(proof[k]) is str for k in proof if k!="sha256_lf") and
         (proof["trial"],proof["site"],proof["side"],proof["geometry_commit"])==
         ("E020","EIMMARTA","RR",GEOMETRY) and
         proof["custody_commit"]==CUSTODY_COMMIT,
         "prereg_identity")
    pins=proof["sha256_lf"]
    need(type(tables) is dict and type(pins) is dict and pins.keys()==tables.keys()==HEADERS.keys()
         and all(type(k) is str and type(v) is str and re.fullmatch("[0-9a-f]{64}",v)
                 for k,v in pins.items()),"public_table_set")
    need(all(pins[k]==v for k,v in HORIZONTAL.items()),"horizontal_pins")
    need(all(pins[k]==v for k,v in CUSTODY.items()),"custody_pins")
    for name,header in HEADERS.items():
        body=tables[name]
        need(type(body) is bytes and 0<len(body)<8_000_000 and body.isascii() and
             body.startswith(header.encode()+b"\n") and body.endswith(b"\n") and b"\r" not in body
             and b"\n\n" not in body and digest(body)==pins[name],"digest_or_header")
    return {k:csv.DictReader(StringIO(v.decode("ascii")),strict=True) for k,v in tables.items()}


def digest(b):
    return sha256(b).hexdigest()


def archive_rows(rows,inventory):
    need(type(inventory) is dict and len(inventory)==364 and
         all(type(k) is str and type(n) is int and n in (256,512,768) for k,n in inventory.items()),
         "packet_inventory")
    windows,spans,products,occupied = [],{},{},set()
    for r in rows:
        name=r["window"]
        o,seq,count=map(unsigned,name.split("-"))
        first,last,n=(unsigned(r[k]) for k in ("first_record","last_record","nbytes"))
        product=r["product"]
        need(o in ORBIT and o==unsigned(r["orbit"]) and name not in spans and
             1<=count==last-first+1<=3 and first>=1 and first+count<=2**31 and
             n==256*count and unsigned(r["byte_start"])==256*(first-1) and
             unsigned(r["byte_end"])==256*last-1 and
             re.fullmatch(r"LOLARDR_[0-9]{9}",product) and products.setdefault(o,product)==product,
             "window_identity")
        need(r["file"]==name+".bin" and inventory.get(r["file"])==n and
             re.fullmatch("[0-9a-f]{64}",r["sha256"]),"packet_name_size_or_token")
        spans[name]=(o,seq,count,first)
        occupied.update((o,i) for i in range(first,last+1))
        windows.append((name,n,r["sha256"]))
    need(len(windows)==len({h for _,_,h in windows})==364 and
         Counter(r[0] for r in spans.values())=={o:28 for o in ORBIT} and
         len(occupied)==883 and sum(n for _,n,_ in windows)==226048 and len(set(products.values()))==13,
         "archive_coverage")
    return tuple(windows),spans,occupied


def point_rows(xy,matches,spans,occupied):
    points,ids,used,clocks=[],{},set(),{}
    seqs,counts,seen={},Counter(),set()
    for x,m in zip(xy,matches,strict=True):
        name,key=x["window"],x["local_id"]
        o,seq,count,first=spans[name]
        track,met,tick,slot=map(unsigned,x["clock_key"].split("/"))
        j=unsigned(m["record_in_window_0"])
        r=first+j
        need(track==o==unsigned(m["orbit"]) and 0<=j<count and unsigned(m["record"])==r and
             1<=slot==unsigned(m["spot"])<=5 and met<2**31 and tick<HZ and
             name==m["window"] and key==m["local_id"]==f"{o}/{seq+j}/{slot}" and
             m["key"]==f"{o}/{r}/{slot}" and m["clock_key"]==x["clock_key"] and
             key not in ids and m["key"] not in used and x["clock_key"] not in seen,"key_identity")
        flag,off=unsigned(m["flag_u32"]),unsigned(m["off_u16"])
        need(flag<HZ and not flag&0x4ff and degrees(off/20000)<=2,"registered_quality")
        lon,lat=angle(x["lon_e"]),angle(x["lat_n"])
        need(0<=lon<3_600_000_000 and abs(lat)<=900_000_000,"position_domain")
        utc=datetime.fromisoformat(x["utc"])
        need(utc.tzinfo is None,"utc")
        stamp=(met*HZ+tick,off,x["utc"],name,seq+j)
        need(clocks.setdefault((o,r),stamp)==stamp and seqs.setdefault((o,seq+j),r)==r,"split_firing")
        counts[o,r]+=1
        ids[key]=len(points)
        used.add(m["key"])
        seen.add(x["clock_key"])
        points.append(Point(name,key,j*256,slot,met,tick,lon,lat,flag,off))
    need(len(points)==3374 and clocks.keys()==occupied and min(counts.values())>=2,"spot_coverage")
    last={}
    for (o,r),(t,_,utc,name,seq) in sorted(clocks.items()):
        if o in last:
            before,u,site,k=last[o]
            need(t>before and seq>k and datetime.fromisoformat(utc)>datetime.fromisoformat(u),
                 "frame_order")
            if site==name:
                need(30*HZ<=1000*(t-before)<=45*HZ,"frame_cadence")
        last[o]=(t,utc,name,seq)
    return tuple(points),ids


def edge_rows(rows,points,ids,spans):
    pairs,counts,weights=[],Counter(),defaultdict(Fraction)
    for e in rows:
        i,j=ids[e["a"]],ids[e["b"]]
        a,b=points[i],points[j]
        kind="same" if a.base==b.base else "cross"
        den=unsigned(e["weight_denominator"])
        need(a.window==b.window==e["window"] and (a.base,a.slot)<(b.base,b.slot)
             and e["kind"]==kind and den>0,"edge_identity")
        pairs.append((i,j))
        counts[kind]+=1
        weights[spans[a.window][0],kind]+=Fraction(1,den)
    need(counts=={"same":5648,"cross":8179} and len(set(pairs))==len(pairs)
         and all(weights[o,k]==Fraction(1,13) for o in ORBIT for k in counts),"edge_coverage")
    return tuple(pairs)


def prereg(proof,tables,inventory):
    """Before claim: no packet contents. All authority and trusted pins belong to controller."""
    need(type(proof) is dict and type(tables) is dict and type(inventory) is dict,"prereg_type")
    proof,tables,inventory=proof.copy(),tables.copy(),inventory.copy()
    try:
        data=authenticate(proof,tables)
        windows,spans,records=archive_rows(data["archive.csv"],inventory)
        points,ids=point_rows(data["spots.csv"],data["matches.csv"],spans,records)
        edges=edge_rows(data["edges.csv"],points,ids,spans)
    except (TypeError,KeyError,AttributeError,csv.Error) as e:
        raise ValueError("public_metadata") from e
    return Registry(windows,points,edges,proof["custody_commit"])
