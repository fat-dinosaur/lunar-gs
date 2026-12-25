"""UTC bracketing and metadata-only filtering. No RDR identifiers assumed."""
from screen import RAW, K, need
import csv
import calendar
import bisect
from datetime import datetime
import math
from collections import defaultdict
from functools import lru_cache
import numpy as np
from shapely import contains_xy

@lru_cache(maxsize=1)
def catalog(folder):
    asc = []
    for line in (folder/"lro_v68.nrb").read_bytes().splitlines()[2:]:
        v = line.split(maxsplit=5)
        if len(v)<6 or not v[0].isdigit():
            continue
        time = datetime(int(v[1]), list(calendar.month_abbr).index(v[2].decode().title()), int(v[3]),
                        *map(int,v[4].split(b":")))
        asc.append((time,int(v[0])))
    times, ids = zip(*asc)
    need(list(times) == sorted(times), "ascending nodes")
    return times,ids


def passes(rank,box):
    times,ids=catalog(RAW)
    w,e,s,n=box
    groups=defaultdict(list)
    with (RAW/f"points{rank}.xy").open(encoding="ascii") as f:
        for v in csv.DictReader(f):
            t=datetime.fromisoformat(v["utc"])
            j=bisect.bisect_right(times,t)-1
            need(0<=j<len(times)-1,"unbracketed UTC")
            need(w<=float(v["lon"])<=e and s<=float(v["lat"])<=n,"query bounds")
            groups[ids[j]].append(v)
    return groups


def en(r, data):
    lon = np.array([float(v["lon"]) for v in data])
    lat = np.array([float(v["lat"]) for v in data])
    return (lon-r["x"])*K*math.cos(math.radians(r["y"])), (lat-r["y"])*K


def qualify(r,groups,band,cameras):
    rows=[]
    qualified={}
    for o,pts in sorted(groups.items()):
        good=[v for v in pts if 0<=float(v["off"])<=2 and int(v["flag"])==0]
        e,n=en(r,good)
        mask=contains_xy(band["inner"],e,n)
        keep=[p for p,m in zip(good,mask) if m]
        span=float(np.ptp(n[mask]))*1000 if keep else 0.
        nf=len({(v["met"],v["sub"]) for v in keep})
        why=("camera" if o in cameras else "frames" if nf<10 else "span" if span<500 else "eligible")
        if why=="eligible":
            qualified[o]=keep
        rows.append(dict(orbit=o,queried=len(pts),low=len(good),inside=len(keep),
                         frames=nf,north_m=round(span,5),first=min(p["utc"] for p in pts),reason=why))
    return rows,qualified
