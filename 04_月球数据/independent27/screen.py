"""Metadata-only search. No raster, elevation or holdout data are inputs."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from math import (acos, asin, atan2, ceil, cos, degrees, dist, hypot, radians,
                  sin, sqrt, tan)
import csv
import hashlib
import io
import json
import struct
import zipfile
from shapely import Polygon, affinity, box
from shapely.geometry.polygon import orient

HERE = Path(__file__).resolve().parent
PDS = "https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/"
CAT = PDS+"lro-l-lroc-5-rdr/LROLRC_2001/EXTRAS/SHAPEFILE/STEREO_OBSERVATIONS_EQ/STEREO_OBSERVATIONS_EQ_360.ZIP"
SHA = "c06b70e9a3a6c1cc7ea056fa5dc4c4a1ae5e70a7445b545b19495b34d526450b"
R = 1737.4  # km, reference sphere only
K = R*radians(1)
MARGIN = .600
HALF = (.5,2.5)
CORNERS = ("UL","UR","LR","LL")
EARLY,LATE = "2009-09-15","2018-03-11"


def check(value,message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def dbf(data):
    check(digest(data)==SHA,"catalog version changed")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        a = z.read("STEREO_OBSERVATIONS_EQ_360.DBF")
    n,h,step = struct.unpack_from("<IHH",a,4)
    cols = [(a[i:i+11].rstrip(b"\0").decode(),a[i+16]) for i in range(32,h-1,32)]
    check(sum(w for _,w in cols)+1==step and len(a)>=h+n*step,"DBF layout")
    for i in range(n):
        pos = h+i*step
        check(a[pos:pos+1]==b" ","deleted or misaligned")
        pos += 1
        row = {}
        for f,w in cols:
            row[f] = a[pos:pos+w].strip().decode("ascii")
            pos += w
        yield row


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def dl(lon,origin):
    return (lon-origin+180)%360-180


def sphere(a,b):
    y1,y2 = radians(a[1]),radians(b[1])
    s = sin((y2-y1)/2)**2+cos(y1)*cos(y2)*sin(radians(dl(b[0],a[0]))/2)**2
    return 2*R*asin(min(1.,sqrt(max(0.,s))))


def view(row):
    # Unit vector in image-centre East/North/Up, towards the spacecraft.
    lat,sc = map(radians,(float(row["CENTER_LAT"]),float(row["SUB_SC_LAT"])))
    d = radians(dl(float(row["SUB_SC_LON"]),float(row["CENTER_LON"])))
    x,y = cos(sc)*sin(d),cos(lat)*sin(sc)-sin(lat)*cos(sc)*cos(d)
    if hypot(x,y)<1e-12:
        return None
    az = atan2(x,y)
    em = radians(float(row["EMISSN_ANG"]))
    return (sin(em)*sin(az),sin(em)*cos(az),cos(em))


@dataclass
class Obs:
    row: dict
    def __post_init__(self):
        r = self.row
        self.name = r["IMAGE_NAME"]
        self.root,self.side = self.name[:-1], self.name[-1]
        self.orbit = int(r["ORBIT_NUM"])
        self.time = datetime.fromisoformat(r["START_TIME"])
        self.ctr = (float(r["CENTER_LON"]),float(r["CENTER_LAT"]))
        self.sun = (float(r["SUBSOL_LON"]),float(r["SUBSOL_LAT"]))
        self.v = view(r)
        self.px = max(float(r["PX_WIDTH"]),float(r["PX_HEIGHT"]))
        self.pts = [(float(r[k+"_LON"]),float(r[k+"_LAT"])) for k in CORNERS]
        self.span = tuple((min(t),max(t)) for t in zip(*self.pts))

    def usable(self):
        r = self.row
        return (r["QUALITY_ID"]=="0" and r["SAMPLES"]=="5064" and
                0<float(r["RESOLUTION"])<=1.6 and 30<=float(r["INCID_ANG"])<=75 and
                abs(self.ctr[1])<=60 and 0<self.px and self.v and self.v[-1]>.5 and
                max(p[0] for p in self.pts)-min(p[0] for p in self.pts)<180)


def excluded(all_obs):
    old = json.loads((HERE.parent/"eimmart_region"/"exclusion.json").read_text("utf8"))
    centers = set(map(tuple,old["centers_east_north"]))
    roots = set(old["observations_both_sides"])
    orbits = set(old["orbit_exclusions"])
    for r in read_csv(HERE.parent/"next_region"/"queue.csv"):
        centers.add((float(r["x"]),float(r["y"])))
        roots.update(r["exclude_observations"].split("|"))
    for sub in ("new_region","next_region"):
        for r in read_csv(HERE.parent/sub/"cameras.csv"):
            orbits.add(int(r["orbit"]))
            roots.add(r["pid"][:-2])
    centers.update(((187.070043,-5.031936),(15.5,-9.),(348.6,-43.3)))
    roots.update(("M1152990481","M1153004717","M1219519606","M1219526641"))
    orbits.update((21894,21896))
    for s in all_obs:
        if s.root in roots:
            orbits.add(s.orbit)
            if s.root.startswith(("M1219519606","M1219526641")):
                centers.add(s.ctr)
    return sorted(centers),roots,orbits


def frame(center):
    x,y = center
    k = K*cos(radians(y))
    def local(pt):
        return dl(pt[0],x)*k,(pt[1]-y)*K
    def lonlat(pt):
        return (x+pt[0]/k)%360,y+pt[1]/K
    return local,lonlat


def footprint(group):
    if any(max(s.span[k][0] for s in group)>=min(s.span[k][1] for s in group)
           for k in (0,1)):
        return None
    center = tuple(sum(s.ctr[i] for s in group)/len(group) for i in range(2))
    local,lonlat = frame(center)
    p = None
    for s in group:
        poly = Polygon(list(map(local,s.pts)))
        if not poly.is_valid or not poly.equals(poly.convex_hull):
            return None
        p = poly if p is None else p.intersection(poly)
        if p.is_empty or p.area<=0:
            return None
    core = p.buffer(-MARGIN,join_style="mitre")
    if core.is_empty or core.geom_type!="Polygon" or core.area<5:
        return None
    # Centres of all axis-aligned 1 by 5 km rectangles contained in the core.
    possible = core
    for dx in (-HALF[0],HALF[0]):
        for dy in (-HALF[1],HALF[1]):
            possible = possible.intersection(affinity.translate(core,dx,dy))
    if possible.area<1.e-8:
        return None
    pt = possible.centroid
    w = box(pt.x-HALF[0],pt.y-HALF[1],pt.x+HALF[0],pt.y+HALF[1])
    check(core.covers(w),"invalid rectangle")
    xy = lonlat((pt.x,pt.y))
    radius = ceil(50+max(K*(abs(dl(a,xy[0]))+abs(b-xy[1])) for s in group for a,b in s.pts))
    def ring(obj):
        return [lonlat(t) for t in list(orient(obj,sign=1.).exterior.coords)[:-1]]
    return dict(center=xy,projection_origin=center,raw_km2=p.area,core_km2=core.area,
                feasible_centers_km2=possible.area,core=ring(core),rectangle=ring(w),
                clearance_km=w.distance(p.boundary),reserve_km=radius)


def geometry(a,b):
    ray = lambda s: (s.v[0]/s.v[-1],s.v[1]/s.v[-1])
    x,y = ray(a),ray(b)
    bh = dist(x,y)
    angle = degrees(acos(max(-1.,min(1.,sum(i*j for i,j in zip(a.v,b.v))))))
    return dict(ids=[a.name,b.name],theta_deg=angle,baseline_ratio=bh,
                gradient=[x[0]-y[0],x[1]-y[1]],sun_deg=sphere(a.sun,b.sun)/K,
                elapsed_hr=(b.time-a.time).total_seconds()/3600,
                sensitivity_m_px=max(a.px,b.px)/max(1e-10,bh))


def search(rows):
    all_obs = [Obs(r) for r in rows]
    centers,roots,orbits = excluded(all_obs)
    count = Counter(rows=len(all_obs),old_centers=len(centers),old_roots=len(roots),
                    old_orbits=len(orbits))
    orblist = defaultdict(list)
    for s in all_obs:
        if not s.usable():
            continue
        count["single_ok"]+=1
        if s.root in roots or s.orbit in orbits:
            continue
        count["single_identity_ok"]+=1
        orblist[s.orbit].append(s)
    pairs = []
    for orb in sorted(list(orblist)):
        for a in orblist[orb]:
            for delta in range(1,5):
                for b in orblist.get(orb+delta,[]):
                    if a.side!=b.side or a.root==b.root or any(
                        a.row[k]!=b.row[k] for k in ("ASCORDESC","FLIGHT_DIR","SUN_DIRECT")):
                        continue
                    if not 0<(b.time-a.time).total_seconds()<=36000:
                        continue
                    if abs(a.ctr[0]-b.ctr[0])>1.5 or abs(a.ctr[1]-b.ctr[1])>6.:
                        continue
                    g = geometry(a,b)
                    if g["sun_deg"]>5 or not 15<=g["theta_deg"]<=45:
                        continue
                    count["pair_angles"]+=1
                    p = footprint((a,b))
                    if p is not None:
                        pairs.append((a,b,g,p["center"]))
    count["pair_rectangle"] = len(pairs)
    # Longitude does not wrap here. Do not count a candidate twice.
    cells = defaultdict(list)
    for i,(_,_,_,(x,y)) in enumerate(pairs):
        cells[int(x//3),int(y//6)].append(i)
    found = []
    for i,(a,b,g,p) in enumerate(pairs):
        u,v = int(p[0]//3),int(p[1]//6)
        for j in (j for x in range(u-1,u+2) for y in range(v-1,v+2)
                  for j in cells[x,y] if j>i):
            c,e,f,q = pairs[j]
            if abs(q[1]-p[1])>6 or abs(q[0]-p[0])>3:
                continue
            if (c.time-b.time).total_seconds()<180*86400:
                continue
            group = (a,b,c,e)
            if len({s.orbit for s in group})!=4 or len({s.root for s in group})!=4:
                continue
            w = footprint(group)
            if w is None:
                continue
            count["four_rectangle"]+=1
            near = min(sphere(w["center"],p0) for p0 in centers)
            if near<=300+w["reserve_km"]:
                continue
            count["isolated"]+=1
            early = EARLY<=a.row["START_TIME"][:10] and e.row["START_TIME"][:10]<=LATE
            diff = a.side!=c.side
            count[f"early_{int(early)}_switch_{int(diff)}"]+=1
            ids = [s.name for s in group]
            score = max(g["sensitivity_m_px"],f["sensitivity_m_px"])
            key = (not early,not diff,round(score,6),-round(w["core_km2"],6),ids)
            found.append(dict(sort=key,ids=ids,orbits=[s.orbit for s in group],
                              angle=[g["theta_deg"],f["theta_deg"]],sensitivity=score,
                              gap_days=(c.time-b.time).total_seconds()/86400,
                              old_km=near,**w))
    return dict(count),sorted(found,key=lambda x:x["sort"])
