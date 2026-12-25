"""Immutable E008 key and HTTP-range contract. No network or raw files."""
import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SITES = HERE.parent/"lunokhod_sites"
CACHE = HERE.parents[1]/"local/lunokhod_raw"
BASE = "https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/"
FMT = BASE+"label/lolardr.fmt"
ORBITS = (1028,1723,2593,5200,6243,7460,8155,8850)
INPUTS = {
    "points.csv":"ced1281cb11ba270678296d890c28464f031de4ebc9a09deb59e03d14e48b2af",
    "centers.csv":"13029d0d57efc5267cd55c796c2a21fa7ee205088bad5feda724a37b31210faf",
    "kernels.csv":"451b4f99e445bdfcf0b82bccd6b62b2fa207859b4b78ac6938adf40d53e63dda",
    "sources.csv":"02ee834841357340f256a9099588a3b7c0a25f952a7fa8b3f1e01e9f377e91e7",
    "lock.json":"85d0f4851cd85898dd81ef0b6ebd5710da90410d111f2d587a3c5358eb7ab224"
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path,rows,create=False):
    if isinstance(rows,list):
        f = io.StringIO()
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        text = f.getvalue()
    else:
        text = json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if create:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
    else:
        need(path.read_text("utf8")==text, "mismatch: "+path.name)
    return sha(text.encode("utf8"))


def e7(deg):
    v = Decimal(deg)*10**7
    need(v==int(v),"angular precision")
    return int(v)


def contract(create=False):
    files = {}
    for name,digest in INPUTS.items():
        value = (SITES/name).read_bytes().replace(b"\r\n",b"\n")
        need(sha(value)==digest,name)
        if name.endswith(".csv"):
            files[name] = list(csv.DictReader(io.StringIO(value.decode("ascii"))))
    kernels = {int(k["orbit"]):k for k in files["kernels.csv"]}
    sources = {int(k["orbit"]):k for k in files["sources.csv"]}
    need(tuple(kernels)==tuple(sources)==ORBITS,"orbit set")
    groups = defaultdict(list)
    points = {}
    for p in files["points.csv"]:
        o,r,s = (int(p[k]) for k in ("orbit","record","spot"))
        key = f"{o}/{r}/{s}"
        need(key==p["key"] and key not in points and o in ORBITS and r>0 and 1<=s<=5,"invalid key")
        e7(p["lon_e_deg"])
        e7(p["lat_n_deg"])
        groups[p["site"]].append(key)
        points[key] = p
    windows = []
    records = set()
    for c in files["centers.csv"]:
        site = c["site"]
        o,i,n = (int(c[k]) for k in ("orbit","first_record","frames"))
        j = i+n-1
        keys = groups[site]
        need(1<=n<=3 and keys==c["point_keys"].split("|"),"site")
        need({(int(points[k]["orbit"]),int(points[k]["record"])) for k in keys}==
             {(o,v) for v in range(i,j+1)},"no unlisted frames")
        for r in range(i,j+1):
            need((o,r) not in records,"shared record")
            records.add((o,r))
        pid = kernels[o]["product"]
        url = kernels[o]["url"]
        need(pid==sources[o]["product"] and re.fullmatch(re.escape(BASE)+
             r"data/lola_rdr/lro_[a-z0-9_]+/"+pid.lower()+r"\.lbl",url),"archive")
        windows.append(dict(orbit=o,product=pid,site=site,first_record=i,last_record=j,
                            byte_start=256*(i-1),byte_end=256*j-1,nbytes=256*n,
                            spots=len(keys),point_keys="|".join(keys)))
    windows.sort(key=lambda v:(v["orbit"],v["first_record"]))
    need((len(windows),len(records),len(points),sum(v["spots"] for v in windows))==
         (219,612,1266,1266),"frozen counts")
    digest = dump(HERE/"windows.csv",windows,create)
    plan = dict(trial="E008",selection_commit="2a6b8a70897eb0a936d862468db4f8da07d730d0",
                selection_sha256_lf=INPUTS,windows_sha256_lf=digest,orbits=ORBITS,
                sites=len(windows),frames=len(records),spots=len(points),bytes=sum(v["nbytes"] for v in windows),
                record_bytes=256,record_origin=1,spot_origin=1,
                geometry_only_offsets_zero_based_inclusive={"met":[0,3],"subseconds":[4,7],
                "longitude_e7":"40*i..40*i+3","latitude_e7":"40*i+4..40*i+7"},
                geometry_endian="little",frame="MEAN EARTH/POLAR AXIS OF DE421",
                schema=FMT,labels=[k["url"] for k in kernels.values()],
                download_cap_bytes=400000000,score_authorized=False)
    dump(HERE/"protocol.json",plan,create)
    return windows,points,kernels


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--create",action="store_true")
    w,p,k = contract(a.parse_args().create)
    print(len(k),len(w),len(p),sum(r["nbytes"] for r in w))
