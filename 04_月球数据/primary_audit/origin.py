"""R159. Run from the public repository root, with this folder on the script path."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd().resolve()
BASE = ROOT / "local/observations/E032"
PIDS = ("M188670665RC", "M188684964RC")
SHIFT = {"base": (0, 0), "east": (2, 0), "west": (-2, 0), "north": (0, 2), "south": (0, -2)}
SCALE = 3.05185094759972e-5
LINES = ((12696, 19179), (12814, 19164))
SPECIAL = ("missing_constant", "low_representation_saturation", "low_instrument_saturation",
           "high_instrument_saturation", "high_representation_saturation")
PREFIX = ("https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/"
          "pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/")


def check(test, name):
    if not test:
        raise ValueError(name)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def safe_file(path):
    check(path.resolve() == path and path.is_file() and BASE in path.parents, "not a pinned receipt path")
    return path


def read(path):
    return safe_file(path).read_bytes()


def camera_api():
    # Only the authorised A entry points. No fetching.
    sys.path.insert(0, str(ROOT/"04_月球数据"))
    try:
        import spiceypy
    except ModuleNotFoundError:
        sys.path.append(str(ROOT/"local/pkg/Lib/site-packages"))
        import spiceypy
        sys.path.pop()
    import repeat_projection as rp
    check(Path(rp.__file__).resolve().parent == ROOT/"04_月球数据/repeat_projection", "camera origin")
    return rp


def csv_pair(name):
    with (HERE.parent/"independent27"/name).open(encoding="utf-8-sig", newline="") as f:
        return {r["pid"]: r for r in itertools.islice(csv.DictReader(f), 4) if r["pid"] in PIDS}


def verify_label(pid, receipt):
    folder = BASE/pid
    record, attached = csv_pair("products.csv")[pid], csv_pair("headers.csv")[pid]
    xml, label = read(folder/"label.xml"), read(folder/"header.bin")
    check(len(label) == 5064 and sha(label) == receipt["header_sha256"] == attached["header_sha256"], "header")
    check(len(xml) == int(record["xml_bytes"]) and sha(xml) == record["xml_sha256"] ==
          receipt["xml_sha256"], "XML")
    check(record["xml"] == receipt["xml"] == PREFIX+pid+".xml" and
          record["img"] == receipt["source"] == PREFIX+pid+".IMG", "original URL")
    root = ET.fromstring(xml)
    f = root.find("{*}File_Area_Observational")
    a = f.find("{*}Array_2D_Image")
    fields = dict(re.findall(r'(?m)^[ \t]*([\w:^]+)\s*=\s*"?([^"\r\n]+)',
                             label.decode("ascii")))
    fields = {k: v.strip() for k, v in fields.items()}
    for key, value in dict(PDS_VERSION_ID="PDS3", PRODUCT_ID=pid, ORIGINAL_PRODUCT_ID=record["source_id"],
                           RECORD_TYPE="FIXED_LENGTH", RECORD_BYTES="5064", FILE_RECORDS="104449",
                           LABEL_RECORDS="1", LINES="52224", LINE_SAMPLES="5064", SAMPLE_BITS="16",
                           SAMPLE_TYPE="LSB_INTEGER", UNIT="Scaled I/F", VALID_MINIMUM="-32752",
                           FRAME_ID="RIGHT", CROSSTRACK_SUMMING="1", PRODUCT_VERSION_ID="v1.9",
                           ORBIT_NUMBER=record["orbit"], DATA_QUALITY_ID="0",
                           **{"^IMAGE":"2"}).items():
        check(fields[key] == value, key)
    for key in ("spacecraft_clock_start_count", "spacecraft_clock_stop_count", "spacecraft_clock_preroll_count"):
        check(root.findtext(".//{*}"+key) == fields[("LRO:" if "preroll" in key else "")+key.upper()], key)
    for tag in ("start", "stop"):
        check(datetime.fromisoformat(root.findtext(".//{*}"+tag+"_date_time")) ==
              datetime.fromisoformat(fields[tag.upper()+"_TIME"]+"Z"), tag)
    axes = [(x.findtext("{*}sequence_number"), x.findtext("{*}axis_name"), x.findtext("{*}elements"))
            for x in a.findall("{*}Axis_Array")]
    check(axes == [("1","Line","52224"),("2","Sample","5064")] and
          a.findtext("{*}axis_index_order") == "Last Index Fastest", "order")
    check(f.findtext("{*}File/{*}file_name") == pid+".IMG" and a.findtext("{*}offset") == "5064"
          and a.find("{*}offset").get("unit") == "byte" and
          f.findtext("{*}Header/{*}object_length") == "5064", "layout")
    check(int(f.findtext("{*}File/{*}file_size")) == receipt["product_size"] ==
          5064 + 2*52224*5064 == int(fields["FILE_RECORDS"])*5064, "size")
    e = a.find("{*}Element_Array")
    check(e.findtext("{*}data_type") == "SignedLSB2" and e.findtext("{*}unit") == "Scaled I/F" and
          float(e.findtext("{*}scaling_factor")) == SCALE == float(fields["SCALING_FACTOR"])
          and float(e.findtext("{*}value_offset","0")) == 0., "I/F")
    specials = {v.tag.split("}")[-1]: int(v.text) for v in a.find("{*}Special_Constants")}
    check(specials == dict(zip(SPECIAL, range(-32768,-32763)), valid_minimum=-32752), "codes")
    check([int(fields[k]) for k in ("NULL","LOW_REPR_SATURATION","LOW_INSTR_SATURATION",
          "HIGH_INSTR_SATURATION","HIGH_REPR_SATURATION")] == list(range(-32768,-32763)), "PDS3 codes")
    version = json.loads(read(folder/"version.json"))
    md5 = f.findtext("{*}File/{*}md5_checksum")
    check(md5 == record["img_md5_from_label"] == receipt["declared_md5"] and
          version == receipt["version"] and version["etag"] == '"'+md5+'"' and version["modified"], "version")
    return version


def sources():
    receipts = json.loads(read(BASE/"receipt.json"))
    check(set(receipts) == set(PIDS), "only A")
    data, report = [], {}
    for pid, (a,b) in zip(PIDS, LINES, strict=True):
        r = receipts[pid]
        v = verify_label(pid, r)
        check([a,b] == r["line_bounds"] and r["partition_rows"] == [512,701] and
              [r["byte0"],r["byte1"]] == [5064+x*10128 for x in (a,b)], "limits")
        raw = bytearray((b-a)*10128)
        n = 0
        for stride in (512,701):
            for i in range(a,b,stride):
                j = min(i+stride,b)
                path = BASE/pid/f"lines-{i}-{j}.bin"
                buf = read(path)
                meta = json.loads(read(path.with_suffix(".json")))
                start, stop = (i-a)*10128, (j-a)*10128
                check(len(buf) == stop-start and meta == dict(start=r["byte0"]+start,
                      stop=r["byte0"]+stop, version=v, sha256=sha(buf)), "range receipt")
                if stride == 512:
                    raw[start:stop] = buf
                else:
                    check(memoryview(raw)[start:stop] == buf, "partition disagreement")
                n += 1
        check(sha(raw) == r["rows_sha256"] and n == 23, "row digest")
        data.append(raw)
        report[pid] = dict(partitions=n, byte_count=len(raw), sha256=sha(raw),
                           xml=r["xml_sha256"], header=r["header_sha256"])
    return data, report


def grids():
    with (HERE.parent/"primary_gate/intervals.csv").open("rb", buffering=0) as f:
        text = b"".join(f.readline() for _ in range(121)).replace(b"\r\n",b"\n")
    check(sha(text) == "dc8d54da53dcba10daa01fea6cf21a16a8f6c2f562bce395b6da33f7dace366f", "A limits")
    rows = list(csv.DictReader(text.decode().splitlines()))
    result = {}
    for k in range(-7,8):
        both = [r for r in rows if r["half_m"]=="164" and int(r["k"])==k]
        check([r["group"] for r in both] == list(PIDS), "order")
        lo, hi = max(float(r["low_m"]) for r in both), min(float(r["high_m"]) for r in both)
        result[k] = np.array(sorted({lo,hi} | {j*.5 for j in range(int(np.ceil(2*lo)),int(2*hi)+1)}))
    check(sum(map(len,result.values())) == 188813, "grid count")
    return result


def rectangle(cam,k,h):
    e,n,z = np.array(list(itertools.product([-164,164], [256*k-164,256*k+164], h[[0,-1]]))).T
    q = cam.project(e,n,z,min_margin=64.)
    check(q.valid.all(), "corners")
    return [int(q.line.min())-3, int(np.ceil(q.line.max()))+4,
            int(q.sample.min())-3, int(np.ceil(q.sample.max()))+4]


def decode(raw,index,box):
    y,b,x,r = box
    first,last = LINES[index]
    check(first <= y < b <= last and 26 <= x < r <= 5018, "unauthorised bounds")
    # Unpack only approved columns. Independent byte planes, sign extension via int32.
    bytes2 = np.ndarray((b-y,r-x,2), np.uint8, buffer=raw,
                        offset=(y-first)*10128+2*x, strides=(10128,2,1))
    packed = sha(bytes2.tobytes(order="C"))
    code = (bytes2[...,1].astype(np.int32) << 8) + bytes2[...,0]
    code[code >= 32768] -= 65536
    valid = code >= -32752
    pic = np.where(valid, code*SCALE, np.nan)
    def quant(data,fractions):
        a = data[np.isfinite(data)]
        return np.quantile(a, fractions).tolist() if a.size else None
    quality = dict(bounds=box, sha256=packed,size=int(code.size),valid=int(valid.sum()),
                   nonpositive=int((pic<=0.).sum()), unknown_reserved=int(((code>=-32763)&~valid).sum()),
                   special={s:int((code==i-32768).sum()) for i,s in enumerate(SPECIAL)},
                   quantiles=quant(pic,[0,.01,.1,.5,.9,.99,1]),
                   abs_horizontal=quant(abs(pic[:,1:]-pic[:,:-1]),[.5,.9,.99]),
                   abs_vertical=quant(abs(pic[1:]-pic[:-1]),[.5,.9,.99]))
    return pic,quality


def quality_pass(data,cams,all_h):
    summary = []
    for idx,pid in enumerate(PIDS):
        boxes = [rectangle(cams[pid],k,h) for k,h in all_h.items()]
        check((min(w[0] for w in boxes),max(w[1] for w in boxes))==LINES[idx],"row envelope")
        for k,box in enumerate(boxes):
            rec = json.loads(read(BASE/"screen01"/f"k{k:02d}.json"))
            check(rec["k"]==k-7 and rec["quality"][pid]["bounds"] == box, "box")
            _,q = decode(data[idx], idx, box)
            check(q == rec["quality"][pid], "quality mismatch")
            summary.append(dict(k=k-7,pid=pid,**{i:q[i] for i in ("sha256","size","valid","nonpositive",
                                                               "unknown_reserved","bounds")}))
    return summary


if __name__ == "__main__":
    data, report = sources()
    print("sources PASS",report,flush=True)
    all_h = grids()
    cams = camera_api().build("primary","A")
    q = quality_pass(data,cams,all_h)
    print("quality PASS",len(q),{s:sum(v[s] for v in q) for s in ("size","valid","nonpositive","unknown_reserved")})
