"""Independent checks of the published tables and regression of the failed initial allocation."""
import csv
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
import math
import unittest
from geometry import (HERE, LOCK, X0, Y0, K, R, ORBITS, endpoint, offsets, inside_exclusion, load,
                      joinable, Frame)
from select_sites import windows, choose


def read(name):
    with (HERE/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ll(row):
    return float(row["lon_e_deg"]),float(row["lat_n_deg"])


def independent_position(lon,lat,e,n):
    # Rotate the local 3D basis in Cartesian coordinates and return lon/lat.
    a,b = math.radians(lon),math.radians(lat)
    x,y,z = math.cos(a),math.sin(a),math.sin(b)
    c = math.cos(b)
    d = math.hypot(e,n)
    v = math.sin(d/R)/d if d else 1/R
    w = math.cos(d/R)
    p = x*c*w+(-y*e-x*z*n)*v
    q = y*c*w+(x*e-y*z*n)*v
    t = z*w+c*n*v
    return math.degrees(math.atan2(q,p)),math.degrees(math.atan2(t,math.hypot(p,q)))


def haversine(a,b):
    x,y = map(math.radians,a)
    u,v = map(math.radians,b)
    s = math.sin((v-y)/2)**2+math.cos(v)*math.cos(y)*math.sin((u-x)/2)**2
    return 2*R*math.asin(math.sqrt(s))


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = read("centers.csv")
        cls.p = read("points.csv")
        cls.e = read("edges.csv")
        cls.data = load()

    def test_freeze(self):
        self.assertEqual(len(self.c),219)
        self.assertEqual(len(self.p),1266)
        self.assertEqual(len(self.e),2579)
        self.assertEqual(len(read("candidates.csv")),15594)
        self.assertEqual(Counter(int(r["orbit"]) for r in self.c),{o:23 if o==8155 else 28 for o in ORBITS})
        self.assertEqual(len(set(r["key"] for r in self.p)),len(self.p))
        self.assertEqual(len(set(r["site"] for r in self.c)),len(self.c))
        self.assertEqual(len(LOCK["exclude_full_lola_orbits"]),19)
        for d,reach,ok in [(97000,0,True),(97001,0,False),(97001,1,True)]:
            self.assertEqual(inside_exclusion(*endpoint(X0,Y0,d,0),reach),ok)
        self.assertEqual({int(t["orbit"]) for t in read("kernels.csv")},set(ORBITS))
        dep = read("dependencies.csv")
        self.assertEqual([a["orbit"] for a in dep if int(a["equal_spk_names"])],
                         ["1028","1723","2593","5200","8850"])
        self.assertEqual([a["orbit"] for a in dep if int(a["fit_matches"])],["2593","5200"])
        for a in read("exposure.csv"):
            self.assertIn(a["orbit_intersection"],("-",""))
            self.assertIn(a["image_intersection"],("-",""))
            self.assertIn(a["centers_in_disk"],("-","0"))

    def test_timing(self):
        def f(o,r,t):
            return Frame(o,r,1,round(t*2**32),"",())
        a = f(1,11,.1)
        for b,ok in [(f(1,12,.136),True),(f(1,13,.136),False),(f(1,12,.18),False),(f(2,12,.136),False)]:
            self.assertEqual(joinable(a,b),ok)

    def test_full_grid(self):
        # For a smooth nonsingular lon/lat map, a linear half-plane margin is minimized
        # on the boundary. Check the 680 perimeter metres at <=1 m spacing independently.
        cos0 = math.cos(math.radians(Y0))
        poly = [(x*cos0,y) for x,y in LOCK["rr_lon_lat_strict_interior"]]
        seg = [(x,y,u-x,v-y,K/math.hypot(u-x,v-y)) for (x,y),(u,v) in zip(poly,poly[1:]+poly[:1])]
        low = math.inf
        for a in self.c:
            for t in range(-85,86):
                for e,n in [(t,-85),(t,85),(-85,t),(85,t)]:
                    lon,lat = independent_position(*ll(a),e,n)
                    low = min(low,min(((lon*cos0-x)*dy-(lat-y)*dx)*scale for x,y,dx,dy,scale in seg))
            for b in self.c:
                if a["site"]>=b["site"]:
                    continue
                x,y=ll(a)
                u,v=ll(b)
                self.assertGreater(max(abs(x-u)*K*cos0,abs(y-v)*K),180)
        self.assertGreater(low,2.0)
        print("Minimum 1 m boundary sample margin (m)",round(low,6))

    def test_keys_and_directions(self):
        edges = {(e["key_a"],e["key_b"]):e for e in self.e}
        self.assertEqual(len(edges),len(self.e))
        pts = {p["key"]:p for p in self.p}
        expected = set()
        for center in self.c:
            keys = center["point_keys"].split("|")
            for k in keys:
                o,r,s = map(int,k.split("/"))
                f = self.data[o][r]
                p, = [p for p in f.pts if p.s==s]
                self.assertEqual(ll(pts[k]),(p.lon,p.lat))
                self.assertEqual(pts[k]["site"],center["site"])
                self.assertEqual((int(pts[k]["met"]),int(pts[k]["tick"]),pts[k]["utc"]),(f.met,f.tick,f.utc))
                e,n = offsets(*ll(center),*ll(pts[k]))
                self.assertLessEqual(max(abs(e),abs(n)),75)
                self.assertAlmostEqual(float(pts[k]["east_m"]),e,places=5)
                self.assertAlmostEqual(float(pts[k]["south_m"]),-n,places=5)
            for a,b in combinations(keys,2):
                d = haversine(ll(pts[a]),ll(pts[b]))
                if 20<=d<=100:
                    expected.add((a,b))
                    row = edges[a,b]
                    kind = "same" if pts[a]["record"]==pts[b]["record"] else "cross"
                    self.assertEqual(row["kind"],kind)
                    self.assertEqual(row["site"],center["site"])
                    self.assertIn(a,pts[b][kind+"_keys"].split("|"))
                    self.assertIn(b,pts[a][kind+"_keys"].split("|"))
                    self.assertAlmostEqual(float(row["distance_m"]),d,places=5)
        self.assertEqual(set(edges),expected)

    def test_exact_weights_and_bias(self):
        mass = defaultdict(Fraction)
        centers = defaultdict(Fraction)
        for e in self.e:
            o = int(e["orbit"])
            a,b = e["key_a"],e["key_b"]
            self.assertEqual(int(a.split("/")[0]),o)
            self.assertEqual(int(b.split("/")[0]),o)
            w = Fraction(1,int(e["inv_weight"]))
            mass[o,e["kind"]]+=w
            centers[e["site"],e["kind"]]+=w
            self.assertAlmostEqual(float(w),float(e["weight"]),places=15)
            # Synthetic integers only. Constant per-orbit offset cancels in both classes.
            def synthetic(k):
                i,j,t = map(int,k.split("/"))
                return j*5+t
            u,v = synthetic(a),synthetic(b)
            self.assertEqual((v+o)-(u+o),v-u)
            # A step by frame cancels only within a firing.
            inc = int(b.split("/")[1])-int(a.split("/")[1])
            self.assertEqual(inc==0,e["kind"]=="same")
        self.assertEqual(mass,{(o,t):Fraction(1,8) for o in ORBITS for t in ("same","cross")})
        for c in self.c:
            for t in ("same","cross"):
                inv = c[t+"_inv_weight"]
                self.assertEqual(centers[c["site"],t],Fraction(1,int(inv)) if inv else 0)

    def test_regression(self):
        pool = windows(self.data)
        with self.assertRaisesRegex(ValueError,"orbit 2593"):
            choose(pool,original=True)
        new = choose(pool)
        self.assertEqual([v.key for sites in new.values() for v in sites],[r["site"] for r in self.c])


if __name__=="__main__":
    unittest.main()
