"""Blind site discovery. Only DBF fields in FIELDS are decoded."""
import csv
import io
import json
import math
from pathlib import Path
import os
for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"

import re
import struct
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
RAW = HERE/"raw"
K = 1737.4*math.pi/180
FIELDS = {
    "NAC_DTMS": {"DTM_NAME", "images", "center_lat", "center_lon", "cov_sqkm", "conv_angle"},
    "NAC_IFPASP_DEMS": {"Name", "Image1", "Image2", "centlat", "centlon", "Im1LE_URL", "Im2LE_URL"}
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(name, data, create=False):
    if isinstance(data, list):
        f = io.StringIO()
        w = csv.DictWriter(f, data[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
        body = f.getvalue()
    else:
        body = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if create:
        with (HERE/name).open("x", encoding="utf8", newline="\n") as f:
            f.write(body)
    else:
        need((HERE/name).read_text("utf8") == body, "changed " + name)


def dbf(root, prefix):
    # Adapt transfer/catalog.py::dbf. Never invoke catalog(), which also reads vertical statistics.
    tail = (root/(prefix+".end")).read_bytes()
    entry, = [m for m in zipfile.ZipFile(io.BytesIO(tail)).infolist() if m.filename.upper().endswith(".DBF")]
    head = (root/(prefix+".compressed")).read_bytes()
    a, b = struct.unpack_from("<HH", head, 26)
    need(head[:4] == b"PK\x03\x04" and head[30:30+a].decode() == entry.filename, prefix)
    start = 30+a+b
    body = zlib.decompress(head[start:start+entry.compress_size], -15)
    need(len(body) == entry.file_size and zlib.crc32(body) == entry.CRC, prefix)
    n, h, stride = struct.unpack_from("<IHH", body, 4)
    cols = [(body[i:i+11].rstrip(b"\0").decode(), body[i+16]) for i in range(32, h-1, 32)]
    need(sum(width for _, width in cols)+1 == stride, "stride")
    for i in range(n):
        pos = h+i*stride
        if body[pos:pos+1] == b"*":
            continue
        pos += 1
        row = {}
        for key, width in cols:
            if key in FIELDS[prefix]:
                row[key] = body[pos:pos+width].decode("latin1").strip()
            pos += width
        need(row.keys() == FIELDS[prefix], "field list")
        yield row


def dist(x, y, x0, y0):
    d = math.radians((x-x0+180)%360-180)
    a, b = math.radians(y), math.radians(y0)
    return math.degrees(2*math.asin(min(1., math.hypot(math.sin((a-b)/2),
                                                       math.sqrt(math.cos(a)*math.cos(b))*math.sin(d/2)))))


def keep(x, y):
    return min(dist(x, y, 23.47, .67), dist(x, y, 102.6, 35.9)) >= 8


def discover(folder,trace=False):
    dtms, other = [list(dbf(folder, p)) for p in FIELDS]
    need([len(dtms), len(other)] == [664, 2102], "catalog sizes")
    index = {frozenset([r["Image1"], r["Image2"]]): r for r in other if r["Image1"] != r["Image2"]}
    audit = []
    out = []
    count = 0
    for d in dtms:
        pair = frozenset(re.findall(r"M\d+", d["images"]))
        if pair not in index:
            continue
        count += 1
        r = index[pair]
        name = d["DTM_NAME"]
        log = dict(name=name,ifpasp=r["Name"],rank="",reason="previous buffer")
        audit.append(log)
        x, y = float(r["centlon"])%360, float(r["centlat"])
        if not keep(x, y) or not keep(float(d["center_lon"]), float(d["center_lat"])):
            continue
        log["reason"]="historic landing site"
        if name.upper().startswith(("APOLLO", "LUNA", "SURVEYOR")):
            continue
        years = [int(re.search(r"/(\d{4})\d{3}/NAC/", r[k]).group(1)) for k in ("Im1LE_URL", "Im2LE_URL")]
        area, theta = float(d["cov_sqkm"]), float(d["conv_angle"])
        log["reason"]="epoch/angle/latitude/area"
        if not (min(years) >= 2010 and max(years) <= 2013 and 15 <= theta <= 50 and abs(y)<=60 and area>=20):
            continue
        log["reason"]="100km deduplication"
        near = sorted(a["Name"] for a in other if pair.isdisjoint([a["Image1"], a["Image2"]])
                      and a["Image1"] != a["Image2"] and abs(float(a["centlat"])-y)*K <= 15
                      and abs((float(a["centlon"])-x+180)%360-180)*K*math.cos(math.radians(y))<=3)
        tier = 1 if area>=40 and abs(y)<=50 else (2 if area>=40 else 3)
        score = min(200, area)*math.sin(math.radians(theta))*math.cos(math.radians(y))
        out.append(dict(name=name, ifpasp=r["Name"], tier=tier, image1=r["Image1"], image2=r["Image2"],
                        x=x, y=y, km2=round(area, 4), angle=theta, near="|".join(near), score=score,
                        path1=r["Im1LE_URL"], path2=r["Im2LE_URL"]))
    need(count == 223, "shared pair count")
    ranked = []
    for r in sorted(out, key=lambda a:(a["tier"], not a["near"], -a["score"], a["name"])):
        if all(dist(r["x"], r["y"], p["x"], p["y"])*K >= 100 for p in ranked):
            ranked.append(r)
    need([(v["image1"], v["image2"]) for v in ranked[:2]] ==
         [("M1113965174", "M1113986482"), ("M1142816646", "M1142830869")],
         "catalog changed, stop before requesting new sites")
    return (ranked,audit,other) if trace else ranked
