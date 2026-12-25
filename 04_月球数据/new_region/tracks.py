"""Map regional metadata to archived passes, then cross-check PDS quality bits."""
import argparse
import bisect
import calendar
import csv
import math
from datetime import datetime
from collections import defaultdict
from pathlib import Path
import numpy as np
from shapely import contains_xy
from screen import K, RAW, need, discover
from scenes import camera_pair, geometry
from gds import bounds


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
    products = {}
    with (folder/"rdrindex.tab").open(encoding="ascii") as f:
        for row in csv.reader(f):
            if "/LOLA_RDR/" not in row[1]:
                continue
            start,stop = (datetime.fromisoformat(a.strip()) for a in row[9:11])
            j = bisect.bisect_left(times,start)
            if 0 < j < len(times):
                i = min((j-1,j), key=lambda k: abs((times[k]-start).total_seconds()))
                if abs((times[i]-start).total_seconds())<=60:
                    products[ids[i]] = (row[1].strip().split("/",2)[2][:-4].lower(), start, stop)
    return times, ids, products


def passes(r, rank, index):
    times, ids, products = index
    with (RAW/f"points{rank}.xy").open(encoding="ascii") as f:
        data = list(csv.DictReader(f))
    w,e,s,n = bounds(r)
    need(all(w<=float(v["lon"])<=e and s<=float(v["lat"])<=n for v in data), "query leakage")
    groups = defaultdict(list)
    for p in data:
        t = datetime.fromisoformat(p["utc"])
        o = ids[bisect.bisect_right(times, t)-1]
        groups[o].append(p)
    return groups


def en(r, data):
    lon = np.array([float(v["lon"]) for v in data])
    lat = np.array([float(v["lat"]) for v in data])
    return (lon-r["x"])*K*math.cos(math.radians(r["y"])), (lat-r["y"])*K


def preliminary(r, groups):
    rows = camera_pair(r)
    bands = geometry(r,rows)
    for orbit, points in sorted(groups.items()):
        if orbit in {a["orbit"] for a in rows}:
            continue
        good = [p for p in points if 0<=float(p["off"])<=2 and int(p["flag"])==0]
        e,n = en(r,good)
        for name,b in bands.items():
            inside = contains_xy(b["inner"],e,n)
            if inside.sum()>=10 and np.ptp(n[inside]) >= .5:
                frames = {(p["met"],p["sub"]) for p,ok in zip(good, inside) if ok}
                if len(frames)>=10:
                    yield orbit,name,len(frames),round(np.ptp(n[inside]).item(),2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("transfer", type=Path)
    p.add_argument("altimetry", type=Path)
    args = p.parse_args()
    ind = catalog(args.altimetry)
    for i,r in enumerate(discover(args.transfer)[:2],1):
        g = passes(r,i,ind)
        print(r["name"],len(g), "unmapped", g.keys()-ind[2].keys())
        print(list(preliminary(r,g)))
