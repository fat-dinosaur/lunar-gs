"""生成 CDR 观测清单与质量统计，先可仅取 8 个小窗口。"""
import argparse
import csv
import hashlib
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from fetch_nac import DATA, IDS, PRIMARY, VIEW, fetch, url, xml_info
from nac import FIRST, HEIGHT, label, layout, map_image, read_strip, strip_path

OUT = Path(__file__).resolve().parent
SPECIAL = ("NULL", "LOW_REPR_SATURATION", "LOW_INSTR_SATURATION",
           "HIGH_INSTR_SATURATION", "HIGH_REPR_SATURATION")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def piece(pid, start, length, size):
    """有整景时原位读取。否则严格校验服务器返回字节区间。"""
    image = DATA / f"{pid}.IMG"
    if image.exists():
        with image.open("rb") as stream:
            stream.seek(start)
            raw = stream.read(length)
            check(len(raw) == length, f"{pid}: short file")
            return raw
    end = start + length - 1
    for attempt in range(6):
        try:
            headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with requests.get(url(pid), headers=headers, stream=True, timeout=(10, 45)) as r:
                r.raise_for_status()
                check(r.status_code == 206 and
                      r.headers.get("Content-Range") == f"bytes {start}-{end}/{size}", pid)
                raw = r.content
                check(len(raw) == length, f"{pid}: short transfer")
                return raw
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def metadata(pid):
    fetch(pid, metadata_only=True)
    xml = DATA / f"{pid}.xml"
    page = (DATA / f"{pid}.html").read_text(encoding="utf-8")
    web = dict(re.findall(r"<td>([^<]+?)</th>\s*<td>([^<]+?)</td>", page))
    root = ET.parse(xml)
    size, md5 = xml_info(xml)
    pds3 = DATA / f"{pid}.lbl"
    offset = int(root.findtext(".//{*}Array_2D_Image/{*}offset"))
    if not pds3.exists():
        pds3.write_bytes(piece(pid, 0, offset, size))
    meta = label(pds3)
    ptr, shape = layout(meta)
    axes = [int(n.text) for n in root.findall(".//{*}Axis_Array/{*}elements")]
    check(meta["PRODUCT_ID"] == pid and meta["ORIGINAL_PRODUCT_ID"] == web["Original product"]
          and web["Product"] == pid[:-1] + "E" and f"/{pid}.IMG" in page, pid)
    check(web["Orbit number"] == meta["ORBIT_NUMBER"] and web["Nac frame"] == meta["FRAME_ID"]
          and root.findtext(".//{*}processing_level") == "Calibrated", pid)
    check(ptr == offset and axes == list(shape) and size == ptr + 2 * shape[0] * shape[1]
          and root.findtext(".//{*}data_type") == "SignedLSB2", pid)
    for key in ("orbit_number", "frame_id", "data_quality_id", "product_version_id",
                "spacecraft_clock_start_count", "spacecraft_clock_stop_count"):
        check(root.findtext(".//{*}" + key) == meta[key.upper()], f"{pid}: {key}")
    for t in ("start", "stop"):
        stamp = datetime.fromisoformat(meta[t.upper() + "_TIME"] + "Z")
        check(stamp == datetime.fromisoformat(root.findtext(f".//{{*}}{t}_date_time")), pid)
    for key, tag in zip(("SCALING_FACTOR", "VALID_MINIMUM", *SPECIAL),
                        ("scaling_factor", "valid_minimum", "missing_constant",
                         "low_representation_saturation", "low_instrument_saturation",
                         "high_instrument_saturation", "high_representation_saturation")):
        check(float(meta[key]) == float(root.findtext(".//{*}" + tag)), f"{pid}: {key}")
    row = dict(product=pid, group="primary" if pid[:-2] in PRIMARY else "backup",
               edr=web["Product"], cdr_version=meta["PRODUCT_VERSION_ID"],
               label_version=root.findtext(".//{*}version_id"),
               orbit=meta["ORBIT_NUMBER"], frame=meta["FRAME_ID"],
               start_utc=meta["START_TIME"] + "Z", stop_utc=meta["STOP_TIME"] + "Z",
               preroll_utc=meta["LRO:PREROLL_TIME"] + "Z",
               sclk_start=meta["SPACECRAFT_CLOCK_START_COUNT"],
               sclk_stop=meta["SPACECRAFT_CLOCK_STOP_COUNT"],
               sclk_preroll=meta["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"],
               exposure_ms=meta["LINE_EXPOSURE_DURATION"].split()[0],
               quality_id=meta["DATA_QUALITY_ID"], lines=shape[0], samples=shape[1],
               offset_bytes=offset, dtype="<i2", scale_iof=meta["SCALING_FACTOR"],
               valid_min=meta["VALID_MINIMUM"], flight_direction=web["Lro flight direction"],
               cross_scan_m=web["Scaled pixel width"], down_scan_m=web["Scaled pixel height"],
               altitude_km=web["Spacecraft altitude"])
    for key in ("Incidence angle", "Emission angle", "Phase angle", "Slew angle", "Sub solar azimuth",
                "Sub spacecraft latitude", "Sub spacecraft longitude", "Center latitude", "Center longitude",
                "Upper left latitude", "Upper left longitude", "Upper right latitude", "Upper right longitude",
                "Lower right latitude", "Lower right longitude", "Lower left latitude", "Lower left longitude"):
        row[key.lower().replace(" ", "_") + "_deg"] = web[key]
    row.update(bytes=size, pds3_image_md5=meta["MD5_CHECKSUM"], pds4_file_md5=md5,
               source_img=url(pid), source_xml=url(pid)[:-3] + "xml", observation_page=VIEW + pid)
    return row, meta


def summarize(data, meta):
    """按 16 位码计数。使用经验分布逆函数，所有分位数均在有效像元上计算。"""
    hist = np.zeros(65536, dtype=np.int64)
    counts = np.zeros(data.shape[1], dtype=np.int64)
    valid_min = int(meta["VALID_MINIMUM"])
    for start in range(0, len(data), 512):
        block = data[start:start+512]
        counts += (block >= valid_min).sum(axis=0)
        hist += np.bincount((block.astype(np.int32) + 32768).ravel(), minlength=65536)
    counts_special = {key.lower(): int(hist[int(meta[key])+32768]) for key in SPECIAL}
    cdf = hist[valid_min + 32768:].cumsum()
    n = int(cdf[-1])
    check(n > 0, "No valid pixels")
    lo, hi = np.flatnonzero(counts)[[0, -1]]
    scale = float(meta["SCALING_FACTOR"])
    stats = dict(total=data.size, valid=n, valid_pct=round(100*n/data.size, 6),
                 first_valid_sample=int(lo), last_valid_sample=int(hi),
                 interior_missing=int((hi - lo + 1)*len(data) - n), **counts_special,
                 other_invalid=int(data.size - n - sum(counts_special.values())),
                 valid_nonpositive=int(cdf[-valid_min]))
    for p in (1, 50, 99):
        dn = np.searchsorted(cdf, n * p / 100, side="left") + valid_min
        stats[f"p{p}_iof"] = round(float(dn)*scale, 9)
    return stats


def narrow(pid, row, meta):
    path = strip_path(pid)
    first = FIRST[pid[:-2]]
    start = row["offset_bytes"] + first * row["samples"] * 2
    length = HEIGHT * row["samples"] * 2
    if not path.exists():
        path.write_bytes(piece(pid, start, length, row["bytes"]))
    raw = np.fromfile(path, "<i2").reshape(HEIGHT, row["samples"])
    iof, origin = read_strip(pid)
    stats = summarize(raw, meta)
    check(origin == first and np.isfinite(iof).sum() == stats["valid"], pid)
    return dict(product=pid, first_line=first, stop_line=first+HEIGHT, first_byte=start,
                last_byte=start+length-1, **stats, sha256=hashlib.sha256(raw.tobytes()).hexdigest())


def complete(pid, row, meta):
    path = DATA / f"{pid}.IMG"
    image, attached = map_image(path)
    check(attached == meta, f"{pid}: inconsistent label")
    size, digest, payload = path.stat().st_size, hashlib.md5(), hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        lead = stream.read(row["offset_bytes"])
        digest.update(lead)
        sha.update(lead)
        for block in iter(lambda: stream.read(8*1024**2), b""):
            digest.update(block)
            payload.update(block)
            sha.update(block)
    check(size == row["bytes"] and digest.hexdigest() == row["pds4_file_md5"], pid + ": whole MD5")
    check(payload.hexdigest() == row["pds3_image_md5"], pid + ": image MD5")
    first = FIRST[pid[:-2]]
    check(image[first:first+HEIGHT].tobytes() == strip_path(pid).read_bytes(), pid + ": strip")
    return dict(product=pid, **summarize(image, meta), full_md5_ok=True, image_md5_ok=True,
                strip_equal=True, sha256=sha.hexdigest())


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(full):
    manifest, strips, complete_stats = [], [], []
    DATA.mkdir(parents=True, exist_ok=True)
    for pid in IDS:
        row, meta = metadata(pid)
        manifest.append(row)
        strip = narrow(pid, row, meta)
        strips.append(strip)
        if full:
            complete_stats.append(complete(pid, row, meta))
        print(pid, "strip OK", strip["valid"], "full OK" if full else "")
    save("manifest.csv", manifest)
    save("strips.csv", strips)
    if full:
        save("full_stats.csv", complete_stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="额外核验 8 幅整景和条带一致性")
    main(parser.parse_args().full)
