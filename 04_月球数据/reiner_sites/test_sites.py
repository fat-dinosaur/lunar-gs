"""Independent geometry-only checker. Does not import the selector, download or open caches."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from itertools import combinations, product
import json
from math import cos, sin, asin, atan2, radians, degrees, hypot, pi, sqrt, dist
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT/"lock.json").read_text("utf8"))
R = 1737400
X0, Y0 = LOCK["center_lon_lat"]
K = R*pi/180
KE = K*cos(radians(Y0))
POLY = [(x*KE,y*K) for x,y in LOCK["ll_lon_lat_strict_interior"]]


def table(name):
    with (ROOT/name).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def vector(x,y):
    x,y = radians(x),radians(y)
    return cos(x)*cos(y),sin(x)*cos(y),sin(y)


def geodesic(u,v):
    return 2*R*asin(dist(vector(*u), vector(*v))/2)


def inside(x,y):
    return all((x*KE-a)*(d-b) > (y*K-b)*(c-a)
               for (a,b),(c,d) in zip(POLY,POLY[1:]+POLY[:1]))


def locate(x,y,points):
    u = vector(x,y)
    east = vector(x+90,0)
    north = vector(x,y+90)
    for pt in points:
        v = vector(*pt)
        angle = geodesic((x,y),pt)/R
        k = R*angle/sin(angle) if angle else R
        for axis in (east,north):
            if abs(sum(a*b for a,b in zip(axis,v))*k)>75:
                return False
    d = sqrt(2)*87/R
    for a,b in product((-1,1),repeat=2):
        v = [cos(d)*m + sin(d)*(a*e+b*n)/sqrt(2) for m,e,n in zip(u,east,north)]
        lon = degrees(atan2(v[1],v[0])) % 360
        if not inside(lon,degrees(asin(v[2]))):
            return False
    return True


def enumerate_independently():
    tracks = defaultdict(dict)
    for rec in table("pool.csv"):
        pts = [(int(rec[f"x{i}"])*1e-7,int(rec[f"y{i}"])*1e-7)
               for i in range(1,6) if rec[f"x{i}"]]
        clock = (int(rec["met"])<<32)+int(rec["tick"])
        tracks[int(rec["orbit"])][int(rec["record"])] = (clock,pts)
    for orbit, track in tracks.items():
        for r in track:
            for length in range(1,4):
                if r+length-1 not in track:
                    break
                batch = [track[k] for k in range(r,r+length)]
                if not all(30*2**32 <= (t2-t1)*1000 <= 45*2**32
                           for (t1,_),(t2,_) in zip(batch,batch[1:])):
                    continue
                if not all(any(20<=geodesic(a,b)<=100 for a,b in combinations(ps,2)) for _,ps in batch):
                    continue
                pts = [pt for _,ps in batch for pt in ps]
                x,y = [(max(z)+min(z))/2 for z in zip(*pts)]
                for move in sorted(range(-65,66),key=lambda i:(abs(i),-i)):
                    lon = x+degrees(move/(R*cos(radians(y))))
                    if locate(lon,y,pts):
                        yield f"{orbit}-{r}-{length}", (move,lon,y)
                        break


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = dict(enumerate_independently())

    def test_all_windows(self):
        rows = table("candidates.csv")
        expected = {(f"{r['orbit']}-{r['first_record']}-{r['frames']}"):int(r["shift_e_m"]) for r in rows}
        self.assertEqual(len(expected),len(rows))
        self.assertEqual(len(expected),6116)
        self.assertEqual({k:t[0] for k,t in self.geometry.items()},expected)

    def test_proof(self):
        proof = table("certificate.csv")
        required = {k for k in self.geometry if k.startswith(("6677-","9805-"))}
        seen = []
        starts = []
        self.assertEqual((len(required),len(proof)),(384,23))
        for row in proof:
            ids = row["window_keys"].split("|")
            seen.extend(ids)
            coords = [self.geometry[key][1:] for key in ids]
            starts.append(coords[0][1])
            self.assertEqual(len(coords),int(row["windows"]))
            planar = max(hypot((x-u)*KE,(y-v)*K) for (x,y),(u,v) in combinations(coords,2))
            sphere = max(geodesic(a,b) for a,b in combinations(coords,2))
            self.assertLess(max(planar,sphere),175.)
            self.assertAlmostEqual(planar,float(row["plane_diameter_m"]),delta=1e-6)
            self.assertAlmostEqual(sphere,float(row["sphere_diameter_m"]),delta=1e-6)
        self.assertEqual(Counter(seen),Counter(required))
        self.assertGreater(min((y-x)*K for x,y in zip(starts,starts[1:])),186.)
        self.assertLess(len(proof),2*12)

    def test_pool_and_times(self):
        by_track = defaultdict(list)
        for row in table("pool.csv"):
            by_track[int(row["orbit"])].append(row)
        self.assertEqual(set(by_track),set(LOCK["eligible_lola_orbits"]))
        self.assertEqual(len({p["utc_date"] for p in table("sources.csv")}),8)
        for p in table("sources.csv"):
            track = by_track[int(p["orbit"])]
            self.assertEqual(len(track),int(p["frames"]))
            self.assertEqual(int(track[0]["record"]),int(p["first"]))
            self.assertEqual(int(track[-1]["record"]),int(p["last"]))
            prev = None
            count = 0
            for rec in track:
                time = int(rec["met"]),int(rec["tick"])
                stamp = datetime.fromisoformat(rec["utc"])
                self.assertEqual(str(stamp.date()),p["utc_date"])
                if prev:
                    self.assertTrue(int(rec["record"])>prev[0] and time>prev[1] and stamp>prev[2])
                prev = int(rec["record"]),time,stamp
                for i in range(1,6):
                    if rec[f"x{i}"]:
                        x,y = (int(rec[f"{q}{i}"])/1e7 for q in ("x","y"))
                        self.assertTrue(inside(x,y))
                        count += 1
            self.assertEqual(count,int(p["spots"]))

    def test_lock_and_stop(self):
        self.assertEqual(LOCK["no_development_radius_m_inclusive"],88000)
        self.assertEqual(len(set(LOCK["exclude_full_lola_orbits"])),16)
        self.assertTrue(set(LOCK["eligible_lola_orbits"]) <= set(LOCK["exclude_full_lola_orbits"]))
        self.assertEqual(LOCK["prediction_pair"],["M1142816646LC","M1142830869LC"])
        self.assertEqual(LOCK["exclude_nac_orbits"],[20465,20467])
        decision = json.loads((ROOT/"summary.json").read_text("utf8"))
        self.assertEqual(decision["decision"],"infeasible")
        self.assertFalse(decision["authorized_for_rdr"])
        self.assertTrue(all(decision[k]==0 for k in ("centers","spots","frames","edges")))


if __name__=="__main__":
    unittest.main()
