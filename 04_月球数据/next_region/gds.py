"""E014 eight-field streaming projection only."""
import math
import re
import time
import xml.etree.ElementTree as ET
from screen import RAW, need
from scenes import request, outside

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


def bounds(bands):
    xs,ys=zip(*(p for b in bands.values() for p in b["lon_lat"]))
    box=[func(op(a)*1000)/1000 for a in (xs,ys)
         for op,func in [(min,math.floor),(max,math.ceil)]]
    w,e,s,n=box
    need(0<=w<e<360 and all(outside(x,y) for x in [w,e] for y in [s,n]),"protected box")
    return box


def job(rank,box,online):
    west,east,south,north=box
    url = (BASE+"query=lolardr&results=v&maxlat=%.3f&minlat=%.3f&westernlon=%.3f&easternlon=%.3f&async=t"
           %(north,south,west,east))
    name = f"job{rank}.xml"
    start=ET.fromstring(request(name,url,online,16000))
    jid=start.findtext("JobId")
    need(jid and jid.isdecimal(),"jobid")
    status=f"status{rank}.xml"
    for i in range(45):
        done=(RAW/status).is_file() and ET.parse(RAW/status).findtext(".//State")=="Finished"
        if online and not done:
            time.sleep(12 if i==0 else 25)
        data=ET.fromstring(request(status,BASE+"jobid="+jid,online,20000,force=not done))
        need(data.findtext(".//jobid")==jid and data.findtext(".//query")=="LOLARDR","job attribution")
        state=data.findtext(".//State")
        if state=="Finished":
            break
        need(online and state not in ("Error","Failed"),"GDS "+str(state))
    need(state=="Finished","pending job")
    for k,v in zip(("westernlon","easternlon","minlat","maxlat"), (west,east,south,north)):
        need(float(data.findtext(".//"+k)) == v, k)
    def url_for(ext):
        s, = [a.text for a in data.iter("URL") if a.text.endswith("_pts_csv."+ext)]
        need(s.startswith("https://oderest.rsl.wustl.edu/output/"), "host")
        return s
    count=int(data.findtext("Count"))
    if count==0:
        return jid,0
    check_schema(request(f"points{rank}.lbl", url_for("lbl"), online, 20000))
    meta=request(f"points{rank}.xy",url_for("csv"),online,count*324+4096,project=project)
    need(meta.count(b"\n")==count+1,"count")
    return jid,count
