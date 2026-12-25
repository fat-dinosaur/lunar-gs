"""Deterministic E013 full window enumeration and equally spaced northing strata."""
from itertools import combinations
from dataclasses import dataclass
import math
from geometry import K, plane, guard, offsets, joinable, pairs, multi, need


@dataclass(frozen=True)
class Window:
    orbit: int
    first: int
    length: int
    lon: float
    lat: float
    east: float
    north: float
    move: int
    merit: tuple

    @property
    def key(self):
        return f"{self.orbit}-{self.first}-{self.length}"

    def frames(self,data):
        return [data[self.orbit][r] for r in range(self.first,self.first+self.length)]

    def spots(self,data):
        return [p for f in self.frames(data) for p in f.pts]


def place(pts):
    mid = lambda a:(min(a)+max(a))/2
    x = mid([a.lon for a in pts])
    y = mid([a.lat for a in pts])
    if max(p.lat for p in pts)-min(p.lat for p in pts)>151/K:
        return
    for move in [0]+[s*j for j in range(1,66) for s in (1,-1)]:
        lon = x+move/(K*math.cos(math.radians(y)))
        if guard(lon,y,87)>0 and all(max(map(abs,offsets(lon,y,p.lon,p.lat)))<=75 for p in pts):
            return lon,y,move


def windows(data):
    allsites = {}
    for o,track in data.items():
        out = []
        for first in sorted(track):
            group = []
            for k in range(3):
                f = track.get(first+k)
                if f is None or (k and not joinable(group[-1],f)) or not list(pairs(f.pts)):
                    break
                group.append(f)
                pts = [p for a in group for p in a.pts]
                center = place(pts)
                if center is None:
                    continue
                lon,lat,move = center
                e,n = plane(lon,lat)
                links = list(pairs(pts))
                sm = [[az for a,b,_,az,_ in links if a.rec==b.rec==v.rec] for v in group]
                x = [(a.rec,b.rec,i) for a,b,_,_,i in links if a.rec!=b.rec]
                local = {(a.key,b.key) for a,b,*_ in links if a.rec==b.rec}
                triangles = [sum(all((i.key,j.key) in local for i,j in combinations(tri,2))
                                 for tri in combinations(f.pts,3)) for f in group]
                merit = (sum(multi(z) for z in sm),sum(t>0 for t in triangles),sum(triangles),
                         sum(map(len,sm)),len(set(x)),len(x))
                out.append(Window(o,first,k+1,lon,lat,e,n,move,merit))
        allsites[o] = sorted(out,key=lambda t:(t.north,t.first,t.length))
    return allsites


def compatible(a,b):
    return max(abs(a.east-b.east),abs(a.north-b.north))>=180


def stratify(ordered,blocked):
    eligible = [v for v in ordered if all(compatible(v,u) for u in blocked)]
    need(eligible, "no feasible site after blocking")
    span = eligible
    a,b = span[0].north,span[-1].north
    for n in range(28,11,-1):
        if b-a<180*(n-1):
            continue
        step = (b-a)/n
        bins = [[] for _ in range(n)]
        for v in eligible:
            bins[min(n-1,int((v.north-a)/step))].append(v)
        if not all(bins):
            continue
        # States end at one window per band. Keep the best prefix with a 180 m northing gap.
        prev = []
        for j,band in enumerate(bins):
            curr = []
            i = 0
            best = ((0,)*8,[]) if j==0 else None
            for v in band:
                while i<len(prev) and v.north-prev[i][1][-1].north>=180:
                    if best is None or prev[i][0]>best[0]:
                        best = prev[i]
                    i += 1
                if best is not None:
                    delta = v.merit+(-abs(v.north-(a+(j+.5)*step)),-abs(v.move))
                    score = tuple(u+w for u,w in zip(best[0],delta))
                    curr.append((score,best[1]+[v]))
            prev = curr
            if not curr:
                break
        if prev:
            return max(prev,key=lambda p:p[0])[1]
    raise ValueError(f"orbit {ordered[0].orbit}: cannot achieve 12 strata")


def choose(allwindows):
    selected = {}
    blocked = []
    for o in sorted(allwindows,key=lambda t:(len(allwindows[t]),t)):
        need(allwindows[o], "no eligible sites")
        found = stratify(allwindows[o],blocked)
        selected[o] = found
        blocked.extend(found)
    return selected
