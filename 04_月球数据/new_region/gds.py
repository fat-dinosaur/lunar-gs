"""Bounded live GDS queries. Keep only the eight listed metadata fields."""
import argparse
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from getmeta import get
from screen import RAW, discover, need, keep
from scenes import camera_pair, geometry

BASE = "https://oderest.rsl.wustl.edu/livegds/?"
FIELDS = {
    1: ("Utc", 1, 28), 2: ("POINT_LONGITUDE", 30, 12), 3: ("POINT_LATITUDE", 43, 12),
    11: ("POINT_SHOT_FLAG", 125, 4), 12: ("POINT_SHOT_NUMBER", 130, 1),
    14: ("MET_SECONDS", 136, 10), 15: ("SUBSECONDS", 147, 13), 23: ("OFFNADIR_ANGLE", 256, 8)
}
COLUMNS = b"utc,lon,lat,flag,spot,met,sub,off"


def check_schema(label):
    text = label.decode("ascii")
    for col, (name, start, size) in FIELDS.items():
        s, = [s for s in text.split("END_OBJECT") if re.search(r"COLUMN_NUMBER\s*=\s*%d\s"%col, s)]
        for key, val in [("NAME", name), ("BYTES", size), ("START_BYTE", start)]:
            need(re.search(r'\b'+key+r'\s*=\s*"?'+str(val)+r'"?\s', s), (key, val))
    need(re.search(r"RECORD_BYTES\s*=\s*324\b", text), "record length")
    need("DEGREES" in s, "angle unit")


def project(stream, limit):
    """Bounded fixed-record projection, no decoding or storing mixed records."""
    out = bytearray(COLUMNS+b"\n")
    total = 0
    pending = b""
    first = True
    for chunk in stream.stream(65536, decode_content=False):
        total += len(chunk)
        need(total <= limit, "size")
        records = (pending+chunk).split(b"\n")
        pending = records.pop()
        for row in records:
            if first:
                need(row.startswith(b"Coordinated_Universal_Time"), "point header")
                first = False
                continue
            need(len(row) == 323 and row[-1:] == b"\r", ("row width", len(row)))
            fields = []
            for _, i, n in FIELDS.values():
                need(row[i+n-1:i+n] == b",", "metadata delimiter")
                fields.append(row[i-1:i+n-1].strip())
            out.extend(b",".join(fields)+b"\n")
    need(not pending and not first, "incomplete query")
    return bytes(out), total


def bounds(r):
    bands = geometry(r, camera_pair(r))
    xs, ys = zip(*(pt for band in bands.values() for pt in band["lon_lat"]))
    need(all(keep(x,y) for x in xs for y in ys), "exclusion")
    return [func(op(a)*1000)/1000 for a in (xs,ys)
            for op,func in [(min,math.floor),(max,math.ceil)]]


def job(folder, rank, submit=False, poll=False):
    r = discover(folder)[rank-1]
    west,east,south,north = bounds(r)
    url = (BASE+"query=lolardr&results=v&maxlat=%.3f&minlat=%.3f&westernlon=%.3f&easternlon=%.3f&async=t"
           %(north,south,west,east))
    print(url)
    if not submit and not poll:
        return
    name = f"job{rank}.xml"
    start = ET.fromstring(get(name, url, 16000) if submit else (RAW/name).read_bytes())
    jid = start.findtext("JobId")
    print("job", jid)
    if not poll:
        return
    status = f"status{rank}.xml"
    done = (RAW/status).is_file() and ET.parse(RAW/status).findtext(".//State") == "Finished"
    data = ET.fromstring(get(status, BASE+"jobid="+jid, 20000, force=not done))
    print(data.findtext(".//State"), data.findtext("Count"))
    if data.findtext(".//State") != "Finished":
        return
    for k,v in zip(("westernlon","easternlon","minlat","maxlat"), (west,east,south,north)):
        need(float(data.findtext(".//"+k)) == v, k)
    def url_for(ext):
        s, = [a.text for a in data.iter("URL") if a.text.endswith("_pts_csv."+ext)]
        need(s.startswith("https://oderest.rsl.wustl.edu/output/"), "host")
        return s
    check_schema(get(f"points{rank}.lbl", url_for("lbl"), 20000))
    meta = get(f"points{rank}.xy", url_for("csv"), 60_000_000, project=project)
    need(meta.count(b"\n") == int(data.findtext("Count"))+1, "count")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("rank", type=int, choices=[1,2])
    p.add_argument("--submit", action="store_true")
    p.add_argument("--poll", action="store_true")
    job(**vars(p.parse_args()))
