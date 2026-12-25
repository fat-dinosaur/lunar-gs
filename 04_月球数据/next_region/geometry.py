"""Spherical geometry for E014. rec means local sorted frame sequence only."""
from screen import need
import math
from dataclasses import dataclass
from itertools import combinations

R=1737400
K=R*math.pi/180


def configure(r,band):
    global X0,Y0,KE,SIDE
    X0,Y0=r["x"],r["y"]
    KE=K*math.cos(math.radians(Y0))
    pts=band["lon_lat"]
    ring=[plane(*p) for p in pts]
    if sum(x*b-a*y for (x,y),(a,b) in zip(ring,ring[1:]+ring[:1]))>0:
        ring.reverse()
    SIDE=[(a,b,c,d,math.hypot(c-a,d-b)) for (a,b),(c,d) in zip(ring,ring[1:]+ring[:1])]
    need(all(margin(*p)>-1e-7 for p in pts),"not convex")


def plane(lon,lat):
    return (lon-X0)*KE,(lat-Y0)*K


def margin(lon,lat):
    """Signed distance to the nearest supporting line of the clockwise convex footprint."""
    x,y = plane(lon,lat)
    return min(((d-b)*(x-a)-(c-a)*(y-b))/norm for a,b,c,d,norm in SIDE)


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
