"""E020 static geometry. No data beyond the public frozen rows."""
import ast
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from io import StringIO
from itertools import combinations
import json
import math

from frozen import (GEO, IDS, METHODS, MODEL, DOMAINS, PIN, REGION, REV, TRACKS, VIEWS,
                    compare, encode, portable, require, sha, snapshot)


R = 1737400.
DEG = math.pi*R/180
LON,LAT = 65.623708,24.1179
C = math.cos(math.radians(LAT))


def table(files,name):
    return list(csv.DictReader(StringIO(files[REGION+name+".csv"].decode("utf-8-sig"))))


def identities(files):
    cameras, tracks = table(files,"cameras"),table(files,"tracks")
    require([r["pid"] for r in cameras]==VIEWS,"pair or order")
    for r,orb in zip(cameras,("14225","14227"),strict=True):
        require(tuple(r[k] for k in ("rank","orbit","frame","version","flight","quality",
                                      "width","lines","summing","bits","sample_type"))==
                ("4",orb,"RIGHT","v1.9","-X","0","5064","52224","1","16","LSB_INTEGER"),
                "scene metadata")
    dates = {}
    query = {int(r["orbit"]) for r in tracks}
    require(len(query)==len(tracks)==29 and sum(int(r["queried"]) for r in tracks)==53119,
            "query summary")
    for r in tracks:
        require((r["rank"],r["side"])==("4","RR") and int(r["queried"])>=int(r["low"])
                >=int(r["inside"])>=int(r["frames"]),"track declaration")
        ok = int(r["frames"])>=10 and float(r["north_m"])>=500
        require(ok==(r["reason"]=="eligible"),"track status")
        if ok:
            dates[int(r["orbit"])] = r["first"][:10]
    require(tuple(sorted(dates))==TRACKS and len(set(dates.values()))==13,"eligible orbit/date")
    meta = json.loads(files[REGION+"audit.json"])
    lock = json.loads(files[REGION+"exclusion.json"])
    require(meta["selection"]["orbits"]==list(TRACKS) and not meta["authorized_rdr"] and
            lock["trial"]=="E020" and not lock["rdr_authorized"] and
            lock["centers_east_north"][-1]==[LON,LAT] and lock["legacy_disk_km"][-1]==76 and
            set(lock["new_orbits"])==query|{7600,7601,14225,14227} and
            set(lock["new_orbits"])<=set(lock["orbit_exclusions"]) and
            set(lock["new_observations"])=={v[:-2] for v in VIEWS}|{"M152445210","M152451994"}
            and set(lock["new_observations"])<=set(lock["observations_both_sides"]) and
            query.intersection({7600,7601})==set(lock["internal_related_query"])=={7601},
            "exclusion declarations")
    require([meta["selection"][k] for k in ("site","rank","side","N","windows","frames",
                                            "spots","same","cross")]==
            ["EIMMARTA",4,"RR",13,364,883,3374,5648,8179],"published denominators")
    # Parse constants as data, never import the delivery modules.
    tree = ast.parse(files[MODEL+"contract.py"])
    literals = {s.targets[0].id:ast.literal_eval(s.value) for s in tree.body
                if isinstance(s,ast.Assign) and getattr(s.targets[0],"id",None)
                in ("SCHEMA","METHODS","MASKS","PIDS","COUNT")}
    require(literals==dict(SCHEMA="E014.image-only.1",METHODS=tuple(METHODS),MASKS=tuple(DOMAINS),
                            PIDS=("M1112885551RC","M1112899753RC"),COUNT=436),"old contract")
    return cameras,dates


def projector(np,cameras):
    """Inside signed distance to all eight corner half-planes, less 600 m."""
    normals, shifts = [],[]
    for row in cameras:
        corners = [(float(row[p+"_E"]),float(row[p+"_N"]))
                   for p in ("Upper left","Upper right","Lower right","Lower left")]
        for (x,y),(u,v) in zip(corners,corners[1:]+corners[:1]):
            a,b = v-y,(x-u)*C
            length = math.hypot(a,b)
            a,b = a/length,b/length
            normals.append([a,b])
            shifts.append(a*(x-LON)*DEG*C+b*(y-LAT)*DEG+600)
    matrix = np.asarray(normals).T
    def clearance(lon,lat,east,north):
        # Spherical exponential map; independent of local cylindrical grid coordinates.
        az = np.arctan2(east,north)
        angle = np.hypot(east,north)/R
        start = math.radians(lat)
        final = np.arcsin(math.sin(start)*np.cos(angle)
                           +math.cos(start)*np.sin(angle)*np.cos(az))
        delta = np.arctan2(np.sin(az)*np.sin(angle)*math.cos(start),
                           np.cos(angle)-math.sin(start)*np.sin(final))
        xy = np.stack(((math.radians(lon-LON)+delta)*R*C,
                       (final-math.radians(LAT))*R),axis=-1)
        return float((xy@matrix-shifts).min())
    return clearance


def offsets(lon,lat,beams):
    lat0 = math.radians(lat)
    for point in beams:
        dy = math.radians(point["lat_N"])
        dx = math.radians(point["lon_E"]-lon)
        east = math.cos(dy)*math.sin(dx)
        north = math.cos(lat0)*math.sin(dy)-math.sin(lat0)*math.cos(dy)*math.cos(dx)
        r = math.hypot(east,north)
        yield R*math.asin(r)*max(abs(east),abs(north))/r if r else 0.


def margins(np,centers,stations,cameras):
    limits = projector(np,cameras)
    axis = np.linspace(-85.,85.,171)
    edge = np.full_like(axis,85.)
    E,N = np.concatenate([edge,-edge,axis,axis]),np.concatenate([axis,axis,edge,-edge])
    a,b = np.array([-87.,87.,87.,-87.]),np.array([-87.,-87.,87.,87.])
    perimeter,inner,extreme,cylinder = [],[],[],[]
    points = []
    attempts = 0
    for row,st in zip(centers,stations,strict=True):
        pos,beams = st["position"],list(st["beams"].values())
        u,v = pos["lon_E"],pos["lat_N"]
        require(abs(v)+math.hypot(87,87)/DEG<26 and C/math.cos(math.radians(26))<1.02,
                "perimeter Lipschitz domain")
        x,y = float(row["east_m"]),float(row["north_m"])
        require(abs((u-LON)*C*DEG-x)<1e-7 and abs((v-LAT)*DEG-y)<1e-7,"region coordinates")
        points.append((x,y,pos["orbit"]))
        def middle(k):
            values = [r[k] for r in beams]
            return (min(values)+max(values))/2
        base = middle("lon_E")
        require(abs(v-middle("lat_N"))<1e-10,"center latitude")
        for i in range(131):
            move = (i+1)//2 if i%2 else -(i//2)
            candidate = base+move/(DEG*math.cos(math.radians(v)))
            attempts += 1
            gap = limits(candidate,v,a,b)
            radius = max(offsets(candidate,v,beams))
            if gap>0 and radius<=75:
                require(move==int(row["move_m"]) and abs(u-candidate)<1e-10,"earlier feasible shift")
                break
        else:
            raise ValueError("no feasible center at "+row["window"])
        inner.append(gap)
        extreme.append(radius)
        cylinder.append(max(abs(z) for point in beams for z in point["es_m"]))
        perimeter.append(limits(u,v,E,N))
    spacing = min(max(abs(x-u),abs(y-v)) for (x,y,o),(u,v,k) in combinations(points,2))
    north = min(abs(y-v) for (x,y,o),(u,v,k) in combinations(points,2) if o==k)
    # Perimeter samples are 1 m apart. The cylindrical map is <1.02-Lipschitz here.
    lower = min(perimeter)-.51-1.e-6
    require(lower>0 and spacing>=180 and north>=180,"inset or spacing")
    return dict(candidates=attempts,nonzero_offsets=sum(int(r["move_m"])!=0 for r in centers),
                min_center_linf_m=spacing,min_same_track_north_m=north,
                min_corner87_margin_m=min(inner),perimeter_sample_min_m=min(perimeter),
                perimeter_lower_m=lower,max_sphere_axis_m=max(extreme),
                max_receipt_axis_m=max(cylinder),grid_pressure_slack_m=96-8.5-max(cylinder))

def denominators(centers,spots,stations,dates):
    require(len(centers)==364 and len(spots)==3374,"table sizes")
    positions = [s["position"] for s in stations]
    require([p["key"] for p in positions]==IDS and
            [p["orbit"] for p in positions]==[o for o in TRACKS for _ in range(28)],
            "roster order")
    require([q["local_id"] for q in spots]==[k for p in positions for k in p["point_keys"]],
            "noncontiguous spot order")
    require(all(s["utc"][:10]==dates[int(s["local_id"].split("/")[0])] for s in spots),
            "selected orbit date")
    timeline = defaultdict(dict)
    for r in spots:
        o,seq,slot = map(int,r["local_id"].split("/"))
        _,met,tick,_ = map(int,r["clock_key"].split("/"))
        require(all(0<abs(float(r[k]))<180 and
                    abs(float(r[k])*1e7-round(float(r[k])*1e7))<1e-5
                    for k in ("lon_e","lat_n")),"coordinate precision")
        timeline[o][seq] = (met*2**32+tick,r["utc"])
    for o,events in timeline.items():
        keys = sorted(events)
        require(all(events[i][0]<events[j][0] and events[i][1]<events[j][1]
                    for i,j in zip(keys,keys[1:])),"out-of-order emissions")
    tallies,mass = defaultdict(Counter),defaultdict(Fraction)
    for st,c in zip(stations,centers,strict=True):
        pos = st["position"]
        o = pos["orbit"]
        tallies[o].update(windows=1,frames=pos["frames"],spots=len(st["beams"]),
                          same=len(st["edges"]),cross=len(st["cross"]))
        for kind,key in (("same","edges"),("cross","cross")):
            for edge in st[key]:
                mass[o,kind] += Fraction(1,edge["inv_weight"])
        # Check the three same-frame topology fields from the center table.
        adj = defaultdict(set)
        az = defaultdict(list)
        for edge in st["edges"]:
            a,b = (st["beams"][edge[k]] for k in ("key_a","key_b"))
            lat,other = math.radians(a["lat_N"]),math.radians(b["lat_N"])
            dx = math.radians(b["lon_E"]-a["lon_E"])
            az[a["record"]].append(math.degrees(math.atan2(math.sin(dx),
                math.cos(lat)*math.tan(other)-math.sin(lat)*math.cos(dx)))%180)
            adj[a["record"]].add((a["spot"],b["spot"]))
        triangles = [sum({(u,v),(v,w),(u,w)}<=pairs for u,v,w in combinations(range(1,6),3))
                     for pairs in adj.values()]
        multi = sum(any(30<=abs(u-v)<=150 for u,v in combinations(angles,2))
                    for angles in az.values())
        require((multi,sum(v>0 for v in triangles),sum(triangles))==
                tuple(int(c[k]) for k in ("multi","closed","triangles")),pos["site"]+" topology")
    require(set(mass.values())=={Fraction(1,13)} and len(mass)==26,"track mass")
    total = sum(tallies.values(),Counter())
    require(total==dict(windows=364,frames=883,spots=3374,same=5648,cross=8179),"population")
    by_orbit = {str(o):dict(**tallies[o],same_weight=str(mass[o,"same"]),
                             cross_weight=str(mass[o,"cross"])) for o in TRACKS}
    return dict(totals=dict(**total,orbits=13,pressure_nodes=total["spots"]*289),
                by_orbit=by_orbit,positions_sha256=sha(encode(positions)),
                clock_keys_sha256=sha(encode([s["clock_keys"] for s in stations])),
                max_spots=max(len(s["beams"]) for s in stations))


def roster(files,modules):
    cameras,dates = identities(files)
    centers,spots,edges = (table(files,k) for k in ("centers","spots","edges"))
    stations = modules.horizontal.reconstruct(centers,spots,edges)
    counts = denominators(centers,spots,stations,dates)
    geometry = margins(modules.identity.np,centers,stations,cameras)
    report = dict(scope="public-horizontal-only",contract_pending=True,
                  official_review=False,revision=REV,pins_sha256=PIN,pids=VIEWS,
                  geometry_sha256={k:sha(files[k]) for k in GEO},
                  query_tracks=29,eligible_dates=len(set(dates.values())),
                  dates=dates,margins=geometry,**counts)
    return stations,report


if __name__=="__main__":
    files = snapshot()
    with portable(files) as modules:
        _,report = roster(files,modules)
        compare("horizontal.json",report)
        print(report["totals"],report["margins"])
