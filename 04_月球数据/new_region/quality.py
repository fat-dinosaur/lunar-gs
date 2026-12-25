"""Check TDC from selected PDS metadata using an exact GDS clock/spot join."""
import argparse
import csv
import io
import re
import struct
from tracks import passes, catalog, preliminary
from screen import discover, RAW, need
from getmeta import get
from pathlib import Path
from datetime import datetime

BASE = "https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/"


def key(p):
    frac = float(p["sub"])*2**32
    need(abs(frac-round(frac)) < .215 and 1<=int(p["spot"])<=5, "subsecond or spot")
    return int(p["met"]), round(frac), int(p["spot"])


def projection(target, start):
    """Only permitted metadata offsets. No mixed record or body digest is retained."""
    def select(stream, limit):
        table = io.StringIO()
        writer = csv.writer(table,lineterminator="\n")
        writer.writerow("record,met,tick,spot,lon_e7,lat_e7,flag,off_u16".split(","))
        # 256-byte little-endian frames. Read only 1:8 for non-target clocks.
        for i in range(limit//256):
            buf = stream.read(256,decode_content=False)
            need(len(buf)==256, "short RDR packet")
            met, tick = struct.unpack_from("<iI",buf,0)
            for spot in target.get((met,tick),()):
                x,y = struct.unpack_from("<ii",buf,40*spot)
                flag, = struct.unpack_from("<I",buf,40*spot+36)
                angle, = struct.unpack_from("<H",buf,240)
                writer.writerow([i+start+1,met,tick,spot,x,y,flag,angle])
        return table.getvalue().encode("ascii"), limit
    return select


def window(points, info):
    stem,t0,t1 = info
    clocks = [datetime.fromisoformat(p["utc"]) for p in points]
    need(t0<=min(clocks)<=max(clocks)<=t1, stem)
    # ODE UTC and RDR start agree to clock precision, allow gaps up to ~23 s.
    lo = int((min(clocks)-t0).total_seconds()*28)-640
    hi = int((max(clocks)-t0).total_seconds()*28)+140
    need(0<lo<hi and hi-lo<=2200, "window")
    return stem, lo, hi


def check(o, points, info, fetch):
    stem, lo, hi = window(points,info)
    target = {}
    for p in points:
        met, tick, spot = key(p)
        target.setdefault((met,tick),[]).append(spot)
    need(all(len(set(a))==len(a) for a in target.values()), "repeated GDS spot")
    name = f"rdr_{o}.xy"
    data = (get(name, BASE+stem+".dat",span=(lo*256,hi*256-1), project=projection(target,lo))
            if fetch else (RAW/name).read_bytes())
    rows = list(csv.DictReader(io.StringIO(data.decode("ascii"))))
    matches = {(int(r["met"]),int(r["tick"]),int(r["spot"])):r for r in rows}
    need(len(matches)==len(rows), "repeated RDR spot")
    return matches


def spot_labels(orbit, info, fetch):
    """Check endpoint labels for the preferred bands, without an extra request per pass."""
    stem,t0,t1 = info
    pid = stem.split("/")[-1].upper()
    name = pid+".lbl"
    data = get(name, BASE+stem+".lbl",20000) if fetch else (RAW/name).read_bytes()
    items = {k:v.strip().strip('"') for k,v in
             re.findall(r"^([A-Z_0-9]+)\s*=\s*([^\r\n]+)", data.decode("ascii"),re.M)}
    need(items["FILE_NAME"]==pid+".DAT" and int(items["ORBIT_NUMBER"])==orbit
         and items["RECORD_BYTES"]=="256" and items["PRODUCT_VERSION_ID"]=="V1.04"
         and items["COORDINATE_SYSTEM_NAME"]=="MEAN EARTH/POLAR AXIS OF DE421"
         and datetime.fromisoformat(items["START_TIME"])==t0
         and datetime.fromisoformat(items["STOP_TIME"])==t1, "RDR label mismatch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("transfer", type=Path)
    p.add_argument("altimetry", type=Path)
    p.add_argument("rank", type=int, choices=(1,2))
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--first", action="store_true")
    args = p.parse_args()
    r = discover(args.transfer)[args.rank-1]
    index = catalog(args.altimetry)
    g = passes(r, args.rank, index)
    for orbit in sorted({o for o,*_ in preliminary(r,g)}):
        if orbit in (1028,8850,3374,11370):
            spot_labels(orbit, index[2][orbit], args.fetch)
        d = check(orbit, g[orbit], index[2][orbit], args.fetch)
        print(orbit, len(d), "/", len(g[orbit]), "TDC",sum(bool(int(a["flag"])&1024) for a in d.values()))
        need(len(d)==len(g[orbit]), "partial join")
        if args.first:
            break


if __name__ == "__main__":
    main()
