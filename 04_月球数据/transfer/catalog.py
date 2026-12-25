"""Read the two DBF members from the beginning and end of the PDS ZIPs."""
import io
import math
import re
import struct
import zipfile
import zlib

from data import DATA, A, B, C, VIEWS, require


def dbf(prefix):
    tail = (DATA/(prefix+".end")).read_bytes()
    entry, = [m for m in zipfile.ZipFile(io.BytesIO(tail)).infolist() if m.filename.upper().endswith(".DBF")]
    head = (DATA/(prefix+".compressed")).read_bytes()
    a, b = struct.unpack_from("<HH", head, 26)
    require(head[:4] == b"PK\x03\x04" and head[30:30+a].decode() == entry.filename, prefix)
    start = 30+a+b
    body = zlib.decompress(head[start:start+entry.compress_size], -15)
    require(len(body) == entry.file_size and zlib.crc32(body) == entry.CRC, prefix)
    n, h, stride = struct.unpack_from("<IHH", body, 4)
    cols = [(body[i:i+11].rstrip(b"\0").decode(), body[i+16]) for i in range(32, h-1, 32)]
    require(sum(size for key, size in cols)+1 == stride, prefix)
    for i in range(n):
        pos = h+i*stride
        if body[pos:pos+1] == b"*":
            continue
        pos += 1
        row = {}
        for key, width in cols:
            row[key] = body[pos:pos+width].decode("latin1").strip()
            pos += width
        yield row


def catalog():
    d = list(dbf("NAC_DTMS"))
    a = list(dbf("NAC_IFPASP_DEMS"))
    index = {frozenset([r["Image1"], r["Image2"]]): r for r in a if r["Image1"] != r["Image2"]}
    shared = [r for r in d if frozenset(re.findall(r"M\d+", r["images"])) in index]
    dtm, = [r for r in shared if "NAC_DTM_"+r["DTM_NAME"] == A]
    primary, = [r for r in a if r["Name"] == B]
    backup, = [r for r in a if r["Name"] == C]
    views = [pid[:-2] for pid in VIEWS]
    for i, key in enumerate([A, B, C]):
        txt = (DATA/(key+"_README.TXT")).read_text(encoding="utf-8", errors="replace")
        require(re.findall(r"(M[0-9]+) L/R", txt) == (views[:2] if i < 2 else views[2:]), key)
    for k, row in enumerate((primary, backup)):
        require([row["Image1"], row["Image2"]] == views[k*2:k*2+2], row["Name"])
    require(set(re.findall(r"M\d+", dtm["images"])) == set(views[:2]), A)
    # A loose screen of scene centers. A positive hit still needs raster checks.
    nearby = {}
    for rec in shared:
        key = rec["DTM_NAME"]
        if key != dtm["DTM_NAME"] and not key.startswith("TYCHOPK"):
            continue
        pair = frozenset(re.findall(r"M\d+", rec["images"]))
        center = index[pair]
        lat, lon = float(center["centlat"]), float(center["centlon"])
        nearby[key] = [r["Name"] for r in a
                       if pair.isdisjoint([r["Image1"], r["Image2"]])
                       and abs(float(r["centlat"])-lat) < .5
                       and abs((float(r["centlon"])-lon+180) % 360-180)*math.cos(math.radians(lat)) < .125]
    require(C in nearby[dtm["DTM_NAME"]], "No second epoch")
    return dict(nearby_other_pairs=nearby, nac_dtm=len(d), ifpasp=len(a), dtm_two_unique_ids_in_ifpasp=len(shared),
                apollo16_same=[r["DTM_NAME"] for r in shared if r["DTM_NAME"].startswith("APOLLO16")],
                tycho_same=[r["DTM_NAME"] for r in shared if r["DTM_NAME"].startswith("TYCHOPK")],
                official_convergence_deg=float(dtm["conv_angle"]),
                source_profiles=int(float(dtm["num_profil"])), rms_m=float(dtm["lola_rms"]),
                terrain_tags=dtm["features"], ifpasp_version=[r["ASPVer"] for r in (primary, backup)])
