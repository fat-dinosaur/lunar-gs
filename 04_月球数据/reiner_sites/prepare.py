"""Optional provenance check against new_region's pre-projected geometry, never product files."""
import argparse
import csv
from hashlib import sha256
import json
from collections import defaultdict
from pathlib import Path
from geometry import LOCK, ORBITS, margin, need, write, HERE, K, X0, Y0
from math import ceil


def projection(path, fields):
    # Only allow the previous pass's deliberately projected text files.
    need(path.suffix==".xy", "unexpected input")
    with path.open("rb") as f:
        keys = f.readline().decode("ascii").strip().split(",")
        idx = [keys.index(k) for k in fields]
        for line in f:
            v = line.rstrip(b"\r\n").split(b",")
            yield [v[j].decode("ascii") for j in idx]


def extract(src):
    need(src.resolve()==HERE.parent/"new_region","only existing metadata authorized")
    a = json.loads((src/"regions.json").read_text("utf8"))["sites"][1]
    need(a["bands"]["LL"]["lon_lat"]==LOCK["ll_lon_lat_strict_interior"]
         and a["gds_all_orbits"]==LOCK["exclude_full_lola_orbits"]
         and a["bands"]["LL"]["orbits"]==list(ORBITS)
         and a["center_lon_lat"]==LOCK["center_lon_lat"]
         and a["cdr_ids"]==LOCK["prediction_pair"],"region changed")
    need(a["preferred"]=="LL" and a["dtm"]=="NAC_DTM_REINER6" and
         a["nac_orbits"]==LOCK["exclude_nac_orbits"] and
         1000*a["no_development_radius_km"]==LOCK["no_development_radius_m_inclusive"],"lock")
    extra = a["other_epoch_catalog_only"][0]
    ids = [s[:-2] for s in a["cdr_ids"]] + [extra["image1"],extra["image2"]]
    need(ids==LOCK["exclude_nac_observations_both_sides"],"quarantine")
    with (src/"cameras.csv").open(encoding="ascii") as f:
        cams = {r["pid"]:r for r in csv.DictReader(f) if r["pid"][:-2] in ids[:2]}
    need(set(cams)=={pid+side for pid in ids[:2] for side in ("LC","RC")} and
         all(int(cams[pid+side]["orbit"])==o for pid,o in zip(ids[:2],a["nac_orbits"])
             for side in ("LC","RC")),"NAC catalog")
    extent = max(K*(abs(float(c[k+"_E"])-X0)+abs(float(c[k+"_N"])-Y0))
                 for c in cams.values() for k in ("Upper left","Upper right","Lower left","Lower right"))
    need(ceil(extent/1000+50)==88,"exclusion radius")
    with (src/"tracks.csv").open(encoding="ascii") as f:
        tracks = {int(t["orbit"]):t for t in csv.DictReader(f) if t["side"]=="LL" and t["site"]=="REINER6"}
    with (src/"checks.csv").open(encoding="ascii") as f:
        products = {int(t["orbit"]):t for t in csv.DictReader(f) if t["site"]=="REINER6"}
    need(set(tracks)==set(ORBITS) and set(ORBITS)<=products.keys(),"LL tracks")
    def pinned(name, digest):
        path = src/"raw"/name
        need(not path.is_symlink() and sha256(path.read_bytes()).hexdigest()==digest,"metadata digest "+name)
    pinned("points2.xy",a["gds_metadata_sha256"])
    stamps = {}
    for stamp,lon,lat,met,sub,s in projection(src/"raw/points2.xy",["utc","lon","lat","met","sub","spot"]):
        key = int(met),round(float(sub)*2**32),int(s),round(float(lon)*1e7)%3600000000,round(float(lat)*1e7)
        need(key not in stamps,"duplicate stamp")
        stamps[key] = stamp
    rows,files = [],[]
    for o in ORBITS:
        track,prod = tracks[o],products[o]
        need(prod["joined"]==prod["keep"] and float(track["off_max_deg"])<=2,"changed prior screen")
        files.append(dict(orbit=o,product=prod["product"],utc_date=track["utc_first"][:10],
                          node=track["node"],record_bytes=256,record_origin=1,spot_origin=1,
                          first=track["rec_first"],last=track["rec_last"],frames=track["frames"],
                          spots=track["spots"],previous_metadata_sha256=prod["projected_sha256"]))
        pinned(f"rdr_{o}.xy",prod["projected_sha256"])
        data = defaultdict(dict)
        for line in projection(src/"raw"/f"rdr_{o}.xy",["record","met","tick","spot","lon_e7","lat_e7"]):
            rec,met,tick,s,x,y = map(int,line)
            x %= 3600000000
            if margin(x/1e7,y/1e7)<=0:
                continue
            utc = stamps[met,tick,s,x,y]
            need(track["utc_first"]<=utc<=track["utc_last"] and 1<=s<=5,"event")
            fr = data[rec,utc,met,tick]
            need(s not in fr,"duplicate spot")
            fr[s] = (x,y)
        need(len(data)==int(track["frames"]) and sum(map(len,data.values()))==int(track["spots"]), "counts")
        for (rec,utc,met,tick),points in sorted(data.items()):
            row = dict(orbit=o,record=rec,utc=utc,met=met,tick=tick)
            for i in range(1,6):
                row[f"x{i}"],row[f"y{i}"] = points.get(i,("",""))
            rows.append(row)
    need(len(rows)==2944 and sum(int(p["spots"]) for p in files)==9561,"frozen LL totals")
    return rows,files


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("--create",action="store_true")
    args = p.parse_args()
    rows,files = extract(args.previous)
    write("pool.csv",rows,args.create)
    write("sources.csv",files,args.create)
