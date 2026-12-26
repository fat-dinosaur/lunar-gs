"""LROC catalog geometry only. PDS CDR Range probes remain inside attached PDS3 labels."""
import math
import re
from pathlib import Path

from screen import K, RAW, need
from shapely import Polygon
from transport import get, history
from catalog import EXCLUDED, outside


def request(name,url,online,limit=40000,span=None,project=None,force=False):
    if not online:
        if not (RAW/name).is_file():
            raise ValueError("incomplete "+name)
        return (RAW/name).read_bytes()
    if not (RAW/name).is_file() or force:
        fail=sum(1 for a in history() if a["name"]==name and "issue" in a)
        need(fail<3,"retry limit")
    for _ in range(3):
        try:
            return get(name,url,limit,span,project,force)
        except Exception:
            if sum(1 for a in history() if a["name"]==name and "issue" in a)>=3 or _==2:
                raise


HOST = "https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/"
VIEW = "https://data.lroc.im-ldi.com/lroc/view_lroc/LRO-L-LROC-3-CDR-V1.0/"
CORNERS = ["Upper left", "Upper right", "Lower right", "Lower left"]


def product(edr, side, online):
    suffix = edr.split("/", 1)[1].replace("LROLRC_0", "LROLRC_1").replace("LE.IMG", side+"C.IMG")
    pid = Path(suffix).stem
    def read(end, url, span=None):
        name = pid+end
        return request(name,url,online,span=span)
    page = read(".html", VIEW+pid)
    allowed={"Product","Orbit number","Line samples","Image lines","Nac line exposure duration",
             "Resolution","Incidence angle","Emission angle","Slew angle","Lro flight direction"}
    allowed.update(c+k for c in CORNERS for k in (" longitude"," latitude"))
    keys={k.decode():v.decode() for k,v in re.findall(rb"<td>([^<]+)</th>\s*<td[^>]*>([^<]*)</td>",page)
          if k in {q.encode() for q in allowed}}
    label = read(".head", HOST+suffix, (0, 2047)).decode("ascii")
    head = {k:v.strip().strip('"') for k,v in re.findall(r"^([A-Z_:0-9]+)\s*=\s*([^\r\n]+)", label, re.M)}
    need(keys["Product"] == pid[:-1]+"E" and head["PRODUCT_ID"] == pid and
         head["ORBIT_NUMBER"] == keys["Orbit number"], pid)
    need(head["RECORD_BYTES"] == "5064" and head["LABEL_RECORDS"] == "1", "CDR header length")
    need(head["DATA_QUALITY_ID"] == "0" and head["PRODUCT_VERSION_ID"] == "v1.9" and
         int(keys["Line samples"]) == 5064 and head["DATA_SET_ID"] == "LRO-L-LROC-3-CDR-V1.0",
         "unsupported mode")
    need(int(head["FILE_RECORDS"]) == 2*int(keys["Image lines"])+1, "record count")
    need(head["FRAME_ID"] == {"L":"LEFT","R":"RIGHT"}[side], "instrument side")
    label += read(".tail", HOST+suffix, (2048, 5063)).decode("ascii")
    for k,v in (("CROSSTRACK_SUMMING", 1), ("LINES", int(keys["Image lines"])),
                ("LINE_SAMPLES", 5064), ("SAMPLE_BITS", 16)):
        need(re.search(r"^\s*"+k+r"\s*=\s*"+str(v)+r"\s", label, re.M), (pid,k))
    exp = re.search(r"LINE_EXPOSURE_DURATION\s*=\s*([\d.]+) <ms>", label)
    need(math.isclose(float(exp[1])*.001, float(keys["Nac line exposure duration"]), abs_tol=5.01e-10), pid)
    need(re.search(r"\bSAMPLE_TYPE\s*=\s*LSB_INTEGER\s", label), "sample type")
    row = dict(pid=pid, frame=head["FRAME_ID"], summing=1, bits=16, sample_type="LSB_INTEGER",
               label_ms=float(exp[1]), orbit=int(head["ORBIT_NUMBER"]), start=head["START_TIME"], stop=head["STOP_TIME"],
               version=head["PRODUCT_VERSION_ID"], quality=int(head["DATA_QUALITY_ID"]),
               sclk=head["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"], width=int(keys["Line samples"]),
               lines=int(keys["Image lines"]), exposure_s=float(keys["Nac line exposure duration"]),
               gsd=float(keys["Resolution"]), incidence=float(keys["Incidence angle"]),
               emission=float(keys["Emission angle"]), slew=float(keys["Slew angle"]),
               flight=keys["Lro flight direction"], cdr=HOST+suffix, view=VIEW+pid)
    for point in CORNERS:
        row[point+"_E"] = float(keys[point+" longitude"])
        row[point+"_N"] = float(keys[point+" latitude"])
    return row


def band(r, side, pair):
    lon, lat = r["x"], r["y"]
    ke = K*math.cos(math.radians(lat))
    def proj(t):
        return Polygon([(((t[k+"_E"]-lon+180)%360-180)*ke, (t[k+"_N"]-lat)*K) for k in CORNERS])
    # Each coordinate rounded to 0.01 deg -> <=215 m norm. 600 m inward also covers detector margins.
    bands = {}
    for side,pair in [(side,pair)]:
        need(pair[0]["orbit"]!=pair[1]["orbit"],"same camera orbit")
        a, b = [proj(p) for p in pair]
        need(all(p.is_valid and p.equals(p.convex_hull) for p in (a,b)), "non-simple CDR proxy")
        inner = a.intersection(b).buffer(-.60, join_style="mitre")
        need(inner.geom_type == "Polygon" and not inner.is_empty, "no inner area")
        edges = list(inner.minimum_rotated_rectangle.exterior.coords)
        w, h = sorted(math.dist(i,j) for i,j in zip(edges, edges[1:3]))
        # Also give an axis-aligned inner rectangle. Scale its bounding box about its centre.
        x0,y0,x1,y1 = inner.bounds
        xb, yb = (x1-x0)/2, (y1-y0)/2
        xmid, ymid = inner.centroid.coords[0]
        from shapely import box
        lo, hi = 0., 1.
        for _ in range(30):
            a0 = (lo+hi)/2
            if inner.contains(box(xmid-a0*xb, ymid-a0*yb, xmid+a0*xb, ymid+a0*yb)):
                lo = a0
            else:
                hi = a0
        bands[side] = dict(inner=inner, area=inner.area, width=w, length=h,
                           guaranteed_xy_km=[2*lo*xb, 2*lo*yb],
                           rect_wnes=[lon+(xmid-lo*xb)/ke, lat+(ymid+lo*yb)/K,
                                      lon+(xmid+lo*xb)/ke, lat+(ymid-lo*yb)/K],
                           lon_lat=[(lon+x/ke,lat+y/K) for x,y in list(inner.exterior.coords)[:-1]])
    return bands[side]




def inspect(r,online=False):
    cams=[]
    bands={}
    issues={}
    for side in ("L","R"):
        pair=[]
        try:
            for path in ("path1","path2"):
                p=product(r[path],side,online)
                cams.append(p)
                pair.append(p)
            b=band(r,side*2,pair)
            w,h=b["guaranteed_xy_km"]
            need(w>=1 and h>=5,"narrow %.4fx%.4f"%(w,h))
            bands[side*2]=b
        except Exception as exc:
            issues[side*2]=str(exc) if isinstance(exc,(ValueError,KeyError)) else type(exc).__name__
    orbits={p["orbit"] for p in cams}
    need(not orbits & EXCLUDED,"protected camera")
    extent=[(p[c+"_E"]%360,p[c+"_N"]) for p in cams for c in CORNERS]
    maxkm=max((K*(abs((x-r["x"]+180)%360-180)+abs(y-r["y"])) for x,y in extent),default=0.)
    radius=math.ceil(50+maxkm)
    need(outside(r["x"],r["y"],radius) and all(outside(x,y) for x,y in extent),"camera isolation")
    return cams,dict(sorted(bands.items(),key=lambda item:(-item[1]["area"],item[0]))),issues,radius
