"""Check only allow-listed identity and geographic metadata in public project manifests."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from geometry import HERE, LOCK, X0, Y0, need, offsets, write


# Each entry specifies a path, then allowed orbit, image and coordinate columns.
SCOPE = [
    ("04_月球数据/altimetry/manifest.csv","orbit","",""),
    ("04_月球数据/independence/lola_tracks.csv","orbit","",""),
    ("01_基础知识/control_audit/exposure_ranges.csv","orbit","",""),
    ("01_基础知识/control_audit/crosswalk.csv","orbit","",""),
    ("04_月球数据/orbit/scenes.csv","ORBIT_NUMBER","PRODUCT_ID",""),
    ("04_月球数据/imagery/manifest.csv","orbit","product","center_longitude_deg center_latitude_deg"),
    ("04_月球数据/transfer/scenes.csv","ORBIT_NUMBER","PRODUCT_ID",""),
    ("04_月球数据/lalt_sites/ranking.csv","orbits","nac_ids","center_lon_E center_lat_N"),
    ("04_月球数据/lalt_orbit/track_windows.csv","","","lon_E lat_N"),
    ("04_月球数据/tiles/centres.csv","","","lon_deg lat_deg")
]


def project(path,fields):
    with path.open("rb") as f:
        cols = f.readline().decode("utf-8-sig").strip().split(",")
        indices = [cols.index(k) for k in fields]
        for row in f:
            # These source prefixes have no quoted commas. Refuse a format change.
            segments = row.rstrip(b"\r\n").split(b",",max(indices)+1)
            need(all(b'"' not in s for s in segments[:max(indices)+1]),"quoted field")
            yield {k:segments[i].decode("ascii").strip() for k,i in zip(fields,indices)}


def audit(root):
    deny = set(LOCK["exclude_full_lola_orbits"]+LOCK["exclude_nac_orbits"])
    reserved = set(LOCK["exclude_nac_observations_both_sides"])
    out = []
    for file,orbit,pid,loc in SCOPE:
        fields = (orbit+" "+pid+" "+loc).split()
        rows = list(project(root/file,fields))
        ids = {int(t) for r in rows for t in r.get(orbit,"").split()}
        names = {t for r in rows for t in re.findall(r"M\d+",r.get(pid,""))}
        need(rows and (not orbit or ids) and (not pid or names),"empty inventory "+file)
        dist = []
        if loc:
            x,y = loc.split()
            dist = [math.hypot(*offsets(X0,Y0,float(p[x]),float(p[y]))) for p in rows]
        digest = hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
        out.append(dict(source=file,fields=" ".join(fields),rows=len(rows),n_orbits=len(ids),n_images=len(names),
                        orbit_intersection="|".join(map(str,sorted(ids&deny))) if orbit else "-",
                        image_intersection="|".join(sorted(names&reserved)) if pid else "-",
                        nearest_center_km=round(min(dist)/1000,3) if dist else "-",
                        centers_in_disk=sum(x<=97000 for x in dist) if dist else "-",
                        metadata_sha256=digest))
    return out


def dependencies(root):
    legacy = list(project(root/"04_月球数据/independence/lola_tracks.csv",["orbit","role","spk"]))
    with (HERE/"kernels.csv").open(encoding="ascii") as f:
        current = list(csv.DictReader(f))
    out = []
    for row in current:
        hits = [old for old in legacy if row["lro_spk"] in old["spk"].split("|")]
        out.append(dict(orbit=row["orbit"],lro_spk=row["lro_spk"],equal_spk_names=len(hits),
                        prior_orbits_roles="|".join(s["orbit"]+"/"+s["role"] for s in hits),
                        fit_matches=sum(s["role"]=="fit" for s in hits),
                        shared_planet_spk=sum(row["planet_spk"] in s["spk"].split("|") for s in legacy)))
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("project",type=Path)
    p.add_argument("--create",action="store_true")
    args = p.parse_args()
    records = audit(args.project)
    for a in records:
        print(a["source"].split("/")[-1],a["rows"],a["n_orbits"],a["orbit_intersection"],
              a["image_intersection"],a["nearest_center_km"],a["centers_in_disk"])
    write("exposure.csv",records,args.create)
    write("dependencies.csv",dependencies(args.project),args.create)
