"""Optional provenance check against new_region's pre-projected geometry, never product files."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from geometry import LOCK, ORBITS, margin, need, write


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
    a = json.loads((src/"regions.json").read_text("utf8"))["sites"][0]
    need(a["bands"]["RR"]["lon_lat"]==LOCK["rr_lon_lat_strict_interior"]
         and a["gds_all_orbits"]==LOCK["exclude_full_lola_orbits"]
         and a["bands"]["RR"]["orbits"]==list(ORBITS)
         and a["center_lon_lat"]==LOCK["center_lon_lat"]
         and a["cdr_ids"]==LOCK["prediction_pair"],"region changed")
    with (src/"tracks.csv").open(encoding="ascii") as f:
        tracks = {int(t["orbit"]):t for t in csv.DictReader(f) if t["side"]=="RR"}
    with (src/"checks.csv").open(encoding="ascii") as f:
        products = {int(t["orbit"]):t for t in csv.DictReader(f)}
    stamps = {}
    for stamp,lon,lat,met,sub,s in projection(src/"raw/points1.xy",["utc","lon","lat","met","sub","spot"]):
        key = int(met),round(float(sub)*2**32),int(s),round(float(lon)*1e7),round(float(lat)*1e7)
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
        data = defaultdict(dict)
        for line in projection(src/"raw"/f"rdr_{o}.xy",["record","met","tick","spot","lon_e7","lat_e7"]):
            rec,met,tick,s,x,y = map(int,line)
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
    return rows,files


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("--create",action="store_true")
    args = p.parse_args()
    rows,files = extract(args.previous)
    write("pool.csv",rows,args.create)
    write("sources.csv",files,args.create)
