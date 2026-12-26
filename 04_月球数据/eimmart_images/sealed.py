"""E020, adapted from next_images at cf4679e. Archive metadata and digest verification. No image interpretation."""
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import math
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT/"local"/"eimmart_images"
PIDS = ("M1098408548RC", "M1098422839RC")
ORBITS = dict(zip(PIDS, (14225, 14227)))
DAYS = dict(zip(PIDS, ("2012213", "2012214")))
TIMING = {
    PIDS[0]: ("2012-07-31T21:14:40.622", "2012-07-31T21:15:02.809", "1/365462080:11337"),
    PIDS[1]: ("2012-08-01T01:12:51.715", "2012-08-01T01:13:13.902", "1/365476371:17367"),
}
SOURCE = ("https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/"
          "pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1012/DATA/SCI/")
HEADER = 5064
MAXXML = 256*1024


def check(value, label):
    if not value:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def archive(pid, ext):
    check(pid in PIDS and ext in (".xml", ".IMG"), "unregistered URL")
    return SOURCE+DAYS[pid]+"/NAC/"+pid+ext


def cache(name):
    permitted = {k+ext for k in PIDS for ext in (".xml", ".lbl", ".IMG.part", ".IMG")}
    check(name in permitted | {"transfer.jsonl", "transfer.lock"}, "unregistered file")
    for p in (ROOT/"local", DEST, DEST/name):
        check(not p.is_symlink() and not p.is_junction(), "linked path")
    file = DEST/name
    if file.exists():
        check(file.is_file() and file.stat().st_nlink == 1, "wrong file type or hardlink")
    return file


def bounded(name, limit):
    p = cache(name)
    check(0 < p.stat().st_size <= limit, "metadata size")
    with p.open("rb") as f:
        data = f.read(limit+1)
    check(len(data) <= limit, "oversize metadata")
    return data


def exposure_matches(xml_ms, camera_ms="0.422933"):
    # PDS4 serializer tolerance from next_images, in milliseconds.
    actual, expected = Decimal(xml_ms), Decimal(camera_ms)
    return (actual.is_finite() and actual.quantize(Decimal("0.000001")) == expected
            and abs(actual-expected) <= 2*Decimal.from_float(math.ulp(float(expected))))


def clock(value):
    check(re.fullmatch(r"1/\d+:\d+", value), "SCLK format")
    sec, frac = map(int, value[2:].split(":"))
    check(0 <= frac < 65536, "SCLK fractional tick")
    return sec*65536+frac


def pair(items, attached=False, complete=False):
    check([i["id"] for i in items] == list(PIDS), "product order")
    a, b = items
    keys = ["orbit", "lidvid", "label_sha256", "archive_md5", "url", "label_url"]
    if attached or complete:
        keys.extend(("original_id", "header_sha256"))
    if complete:
        keys.append("image_sha256")
    check(all(a[k] and b[k] and a[k] != b[k] for k in keys), "duplicate archive identity")
    first, last = a["timing"], b["timing"]
    stop = datetime.fromisoformat(first["stop_date_time"])
    pre = datetime.fromisoformat(last["preroll_time"])
    check(stop < pre and (pre.date()-stop.date()).days == 1 and
          clock(first["spacecraft_clock_stop_count"]) < clock(last["spacecraft_clock_preroll_count"]),
          "day or clock overlap")


def xml_info(pid, raw):
    check(pid in PIDS and 0 < len(raw) <= MAXXML and b"<!DOCTYPE" not in raw.upper() and b"\x00" not in raw, "XML input")
    root = ET.fromstring(raw)

    def one(key):
        matches = root.findall(".//{*}"+key)
        check(len(matches) == 1, "XML cardinality "+key)
        return matches[0]

    def text(key):
        return one(key).text.strip()

    lid = "urn:nasa:pds:lro-l-lroc-3-cdr:lrolrc_1012_data:nac."+pid.lower()
    expected = {"logical_identifier": lid, "file_name": pid+".IMG", "processing_level": "Calibrated",
                "frame_id": "RIGHT", "orbit_number": str(ORBITS[pid]), "product_version_id": "v1.9",
                "data_quality_id": "0", "crosstrack_summing": "1", "data_type": "SignedLSB2",
                "axis_index_order": "Last Index Fastest", "Header/{*}offset": "0",
                "Header/{*}object_length": str(HEADER), "Array_2D_Image/{*}offset": str(HEADER),
                "Header/{*}parsing_standard_id": "PDS3"}
    for k, v in expected.items():
        check(text(k) == v, "XML "+k)
    axes = [(item.findtext("{*}axis_name"), int(item.findtext("{*}elements")))
            for item in root.findall(".//{*}Axis_Array")]
    check(len(axes) == 2 and axes[0][0] == "Line" and axes[1] == ("Sample", HEADER), "XML axes")
    lines = axes[0][1]
    size = int(text("file_size"))
    check(lines == 52224 and size == HEADER*(1+2*lines) and one("file_size").get("unit") == "byte",
          "XML file length")
    checksum = text("md5_checksum").lower()
    check(re.fullmatch("[0-9a-f]{32}", checksum), "missing MD5")
    check(one("line_exposure_duration").get("unit") == "ms", "exposure unit")
    times = {k: text(k) for k in ("preroll_time", "start_date_time", "stop_date_time",
                                   "spacecraft_clock_preroll_count", "spacecraft_clock_start_count",
                                   "spacecraft_clock_stop_count", "line_code", "line_exposure_code",
                                   "line_exposure_duration")}
    utc = [datetime.fromisoformat(times[k]) for k in ("preroll_time", "start_date_time", "stop_date_time")]
    check(all(d.tzinfo == timezone.utc for d in utc) and utc[0] < utc[1] < utc[2]
          and all(d.strftime("%Y%j") == DAYS[pid] for d in utc), "XML UTC")
    start, stop, preroll = TIMING[pid]
    check(utc[1:] == [datetime.fromisoformat(x).replace(tzinfo=timezone.utc) for x in (start, stop)]
          and times["spacecraft_clock_preroll_count"] == preroll, "scheduled exposure")
    ticks = [clock(times["spacecraft_clock_"+k+"_count"]) for k in ("preroll", "start", "stop")]
    check(ticks[0] < ticks[1] < ticks[2] and exposure_matches(times["line_exposure_duration"])
          and times["line_code"].isdigit() and times["line_exposure_code"].isdigit(), "camera timing")
    check(re.fullmatch(r"\d+\.\d+", text("Identification_Area/{*}version_id")), "XML version")
    return dict(id=pid, orbit=ORBITS[pid], frame="RIGHT", version="v1.9", bytes=size, lines=lines,
                samples=HEADER, label_bytes=len(raw), label_sha256=sha(raw), archive_md5=checksum,
                lidvid=lid+"::"+text("Identification_Area/{*}version_id"), timing=times,
                url=archive(pid, ".IMG"), label_url=archive(pid, ".xml"))


def fields(label):
    # 2048 may split the last line. Use only terminated lines for prefix checks.
    out = {}
    for name, val in re.findall(r"^[ \t]*([A-Z0-9_:^]+)[ \t]*=[ \t]*([^\r\n]+)(?=\r?\n)",
                                label.decode("ascii"), re.MULTILINE):
        check(name not in out, "duplicate PDS3 field "+name)
        out[name] = val.strip().strip('"')
    return out


def prefix(pid, first):
    check(pid in PIDS and len(first) == 2048, "prefix size")
    m = fields(first)
    for k, v in {"PDS_VERSION_ID": "PDS3", "PRODUCT_ID": pid, "RECORD_TYPE": "FIXED_LENGTH",
                 "RECORD_BYTES": "5064", "LABEL_RECORDS": "1", "^IMAGE": "2"}.items():
        check(m.get(k) == v, "PDS3 prefix "+k)


def labels(pid, xml, label):
    info = xml_info(pid, xml)
    check(len(label) == HEADER and label.rstrip().endswith(b"\nEND"), "attached label boundary")
    prefix(pid, label[:2048])
    meta = fields(label)
    required = dict(DATA_SET_ID="LRO-L-LROC-3-CDR-V1.0", PRODUCT_TYPE="CDR", PRODUCT_VERSION_ID="v1.9",
                    INSTRUMENT_ID="LROC", FRAME_ID="RIGHT", ORBIT_NUMBER=str(ORBITS[pid]),
                    LINE_SAMPLES="5064", SAMPLE_BITS="16", SAMPLE_TYPE="LSB_INTEGER",
                    CROSSTRACK_SUMMING="1", DATA_QUALITY_ID="0", LINES=str(info["lines"]),
                    FILE_RECORDS=str(info["bytes"]//HEADER))
    t = info["timing"]
    for field in ("LRO:SPACECRAFT_CLOCK_PREROLL_COUNT", "SPACECRAFT_CLOCK_START_COUNT",
                  "SPACECRAFT_CLOCK_STOP_COUNT", "LRO:LINE_EXPOSURE_CODE", "LRO:LINE_CODE"):
        required[field] = t[field.split(":")[-1].lower()]
    required["LINE_EXPOSURE_DURATION"] = "0.422933 <ms>"
    for k, v in required.items():
        check(meta.get(k) == v, "attached label mismatch "+k)
    for k, v in (("LRO:PREROLL_TIME", "preroll_time"), ("START_TIME", "start_date_time"),
                 ("STOP_TIME", "stop_date_time")):
        original = datetime.fromisoformat(meta[k])
        check(original.utcoffset() in (None, timezone.utc.utcoffset(None))
              and original.replace(tzinfo=timezone.utc) == datetime.fromisoformat(t[v]),
              "clock mismatch "+k)
    check(re.fullmatch(r"nacr[\da-fA-F]+", meta["ORIGINAL_PRODUCT_ID"]), "original right camera ID")
    info.update(header_bytes=HEADER, header_sha256=sha(label), original_id=meta["ORIGINAL_PRODUCT_ID"],
                attached_exposure=meta["LINE_EXPOSURE_DURATION"])
    return info


def hashes(fp, info, label):
    fp.seek(0)
    check(fp.read(HEADER) == label and sha(label) == info["header_sha256"], "different IMG header")
    fp.seek(0)
    md5 = hashlib.md5(usedforsecurity=False)
    strong = hashlib.sha256()
    count = 0
    while block := fp.read(2*1024**2):
        md5.update(block)
        strong.update(block)
        count += len(block)
    check(count == info["bytes"] and md5.hexdigest() == info["archive_md5"], "IMG length or archive MD5")
    return strong.hexdigest()


def manifest():
    data = json.loads((HERE/"products.json").read_bytes())
    pair(data, complete=True)
    return {r["id"]: r for r in data}


@contextmanager
def open_verified(pid):
    """For subsequent authorized use only. Returns a verified read-only file at offset zero."""
    check(pid in PIDS, "product not allowed")
    expected = manifest()[pid]
    check(not cache(pid+".IMG.part").exists(), "partial still present")
    header = bounded(pid+".lbl", HEADER)
    info = labels(pid, bounded(pid+".xml", MAXXML), header)
    with cache(pid+".IMG").open("rb") as f:
        info["image_sha256"] = hashes(f, info, header)
        check(encode(info) == encode(expected), "manifest differs")
        f.seek(0)
        yield f


if __name__ == "__main__":
    for product in PIDS:
        with open_verified(product):
            print(product, "full file verified")
