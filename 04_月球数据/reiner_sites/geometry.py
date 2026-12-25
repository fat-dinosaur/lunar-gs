"""Spherical geometry and immutable E013 field definitions. No science payloads."""
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE/"lock.json").read_text("utf8"))
R = LOCK["body_radius_m"]
K = R*math.pi/180
X0, Y0 = LOCK["center_lon_lat"]
KE = K*math.cos(math.radians(Y0))
ORBITS = tuple(LOCK["eligible_lola_orbits"])


def need(ok, why):
    if not ok:
        raise ValueError(why)


def plane(lon,lat):
    return (lon-X0)*KE, (lat-Y0)*K


LL = [plane(*p) for p in LOCK["ll_lon_lat_strict_interior"]]
SIDE = [(a,b,c,d,math.hypot(c-a,d-b)) for (a,b),(c,d) in zip(LL,LL[1:]+LL[:1])]


def margin(lon,lat):
    """Signed distance to the nearest supporting line of the clockwise convex LL footprint."""
    x,y = plane(lon,lat)
    return min(((d-b)*(x-a)-(c-a)*(y-b))/norm for a,b,c,d,norm in SIDE)


need(all(margin(*p)>-1e-7 for p in LOCK["ll_lon_lat_strict_interior"]), "invalid LL")


def offsets(lon,lat,x,y):
    """Spherical logarithm at lon/lat, East and North in metres."""
    d = math.radians(x-lon)
    a,b = math.radians(lat),math.radians(y)
    e = math.cos(b)*math.sin(d)
    n = math.sin(b-a)+2*math.sin(a)*math.cos(b)*math.sin(d/2)**2
    up = math.sin(a)*math.sin(b)+math.cos(a)*math.cos(b)*math.cos(d)
    s = math.hypot(e,n)
    if not s:
        return 0.,0.
    f = R*math.atan2(s,up)/s
    return f*e,f*n


def endpoint(lon,lat,e,n):
    a = math.radians(lat)
    d = math.hypot(e,n)/R
    f = math.sin(d)/(d*R) if d else 1/R
    vertical = math.sin(a)*math.cos(d)+math.cos(a)*n*f
    off = math.atan2(e*f,math.cos(a)*math.cos(d)-math.sin(a)*n*f)
    return lon+math.degrees(off), math.degrees(math.asin(vertical))


def guard(lon,lat,half):
    return min(margin(*endpoint(lon,lat,i*half,j*half)) for i in (-1,1) for j in (-1,1))


def inside_exclusion(lon,lat,reach_m=0.):
    # For a non-circular tile use a conservative enclosing radius.
    need(reach_m>=0 and -90<=lat<=90 and math.isfinite(lon), "invalid tile")
    return math.hypot(*offsets(X0,Y0,lon,lat))<=LOCK["no_development_radius_m_inclusive"]+reach_m+1e-7


@dataclass(frozen=True)
class Spot:
    orbit: int
    rec: int
    s: int
    lon: float
    lat: float

    @property
    def key(self):
        return f"{self.orbit}/{self.rec}/{self.s}"


@dataclass(frozen=True)
class Frame:
    orbit: int
    rec: int
    met: int
    tick: int
    utc: str
    pts: tuple


def joinable(a,b):
    dt = b.met-a.met+(b.tick-a.tick)/2**32
    return a.orbit==b.orbit and b.rec==a.rec+1 and .030<=dt<=.045


def pairs(pts):
    """All distinct 20–100 m undirected edges, A before B. Azimuth at A clockwise from North."""
    for a,b in combinations(pts,2):
        need(a.orbit==b.orbit and (a.rec,a.s)<(b.rec,b.s), "unsorted or mixed points")
        e,n = offsets(a.lon,a.lat,b.lon,b.lat)
        d = math.hypot(e,n)
        if 20<=d<=100:
            az = math.degrees(math.atan2(e,n))%180
            yield a,b,d,az,int(az//15)


def multi(az):
    return any(30<=abs(i-j)<=150 for i,j in combinations(az,2))


def write(name,items,create=False):
    if isinstance(items,list):
        out = io.StringIO()
        w = csv.DictWriter(out, items[0], lineterminator="\n")
        w.writeheader()
        w.writerows(items)
        text = out.getvalue()
    else:
        text = json.dumps(items,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if create:
        with (HERE/name).open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
    else:
        need((HERE/name).read_text("utf8")==text,"changed "+name)
    print(name,len(items),hashlib.sha256(text.encode()).hexdigest()[:16])


def load():
    result = {o:{} for o in ORBITS}
    with (HERE/"pool.csv").open(encoding="ascii") as f:
        for a in csv.DictReader(f):
            o,r = int(a["orbit"]),int(a["record"])
            pts = tuple(Spot(o,r,s,int(a[f"x{s}"])/1e7,int(a[f"y{s}"])/1e7)
                        for s in range(1,6) if a[f"x{s}"])
            need(r not in result[o] and pts and all(margin(p.lon,p.lat)>0 for p in pts),"pool keys")
            result[o][r] = Frame(o,r,int(a["met"]),int(a["tick"]),a["utc"],pts)
    return result
