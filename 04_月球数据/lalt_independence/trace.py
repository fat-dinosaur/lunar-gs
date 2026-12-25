"""Recheck E007 time keys, detached labels and DAF comments only. No network."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

DAYS = {"20080312": 53, "20080326": 48, "20080629": 53}
PAIR = {"M1115627847LC": 16640, "M1115656261LC": 16644}
TS = "SLN-L-LALT-4-TOPO-LGT-TS-V2.0"
SITE = "NAC_IFPASP_52909N137022_1"
MAIN = "lro_es_05_grgm900c_l600.bsp"
ALT = "lrorg_2012350_2013074_v01.bsp"
BUS = "lrosc_2013042_2013052_v02.bc"
NAC = "lrolc_2013031_2013060_v08.bc"
SCLK = "lro_clkcor_2026259_v00.tsc"
IAK = "lro_instrumentAddendum_v05.ti"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_label(path):
    require(path.suffix in {".xml", ".lbl"} and path.stat().st_size < 65536, "label only")
    data = path.read_bytes()
    require(b"\0" not in data, "invalid label")
    return data.decode("ascii"), sha256(data).hexdigest()


def key(src, name):
    found = re.findall(r"^\s*" + re.escape(name) + r'\s*=\s*"?([^"\s]+)', src, re.M)
    require(len(found) == 1, name)
    return found[0]


def ts_check(path, date):
    label, digest = read_label(path)
    for name, value in {"DATA_SET_ID": TS, "PRODUCT_ID": f"LALT_LGT_TS_{date}",
                        "START_TIME": "UNK", "STOP_TIME": "UNK",
                        "PRODUCT_VERSION_ID": "2.0", "COLUMNS": "13"}.items():
        require(key(label, name) == value, name)
    columns = re.findall(r'^\s*NAME\s*=\s*"([^"]+)"', label, re.M)
    require(len(columns) == 13 and columns[:5] == [
        "TI", "UT", "LONGITUDE", "LATITUDE", "ELEVATION"], "TS columns")
    require(not re.search(r'\b(?:ARC|ORBIT)(?:_ID|_NUMBER)?\b', label, re.I), "review arc metadata")
    for text in ("DE421", "Mean Earth/Polar Axis", "UTC (transmit time)", "1737.4 km"):
        require(text in label, text)
    elevation = label.split('"ELEVATION"', 1)[1].split("END_OBJECT", 1)[0]
    require(key(elevation, "FORMAT") == "F9.3" and key(elevation, "UNIT") == "KM", "TS format")
    return digest


def summarize(date, records):
    require(len(records) >= 2, "short group")
    runs = [1]
    steps = Counter()
    for (a, t), (b, u) in zip(records, records[1:]):
        require(t.strftime("%Y%m%d") == u.strftime("%Y%m%d") == date, "mixed dates")
        require(b == a + 1 and u > t, "row or UTC order")
        delta, remainder = divmod(u - t, timedelta(seconds=1))
        require(not remainder, "non-integral UTC step requires review")
        steps[delta] += 1
        if delta == 1:
            runs[-1] += 1
        else:
            runs.append(1)
    start, stop = records[0][1], records[-1][1]
    return dict(rows=len(records), first_row=records[0][0], last_row=records[-1][0],
                start_utc=start.isoformat(timespec="milliseconds"),
                stop_utc=stop.isoformat(timespec="milliseconds"),
                steps_s={str(d): n for d, n in sorted(steps.items())},
                span_s=(stop-start) // timedelta(seconds=1),
                consecutive_1s_run_lengths=runs, one_second_edges=steps[1],
                od_arc_id=None)


def time_groups(meta, cache):
    groups = {d: [] for d in DAYS}
    with (meta / "track_windows.csv").open("rb") as stream:
        require(next(stream).startswith(b"date,row,utc,"), "unexpected key columns")
        for line in stream:
            # Only decode the three leading keys of the orbital metadata table.
            prefix = line[:64].split(b",", 3)
            require(len(prefix) == 4, "bad metadata prefix")
            d, row, utc = (field.decode("ascii") for field in prefix[:3])
            require(d in DAYS, "unexpected group")
            groups[d].append((int(row), datetime.fromisoformat(utc)))
    require({d: len(g) for d, g in groups.items()} == DAYS, "date counts")
    passes = {d: summarize(d, g) for d, g in groups.items()}
    seen = set()
    with (meta.parent / "lalt_sites/passages.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["rank"] != "1":
                continue
            d = row["day"]
            require(d in DAYS and d not in seen, "rank 1 passage")
            seen.add(d)
            p = passes[d]
            for k in ("first_row", "last_row", "start_utc", "stop_utc"):
                require(str(p[k]) == row[k], "passage " + k)
            require(int(row["selected"]) == p["rows"] and
                    float(row["max_dt_s"]) == max(map(int, p["steps_s"])), "passage totals")
            p["label_sha256"] = ts_check(cache / "lalt_sites" / (d + ".lbl"), d)
    require(seen == set(DAYS), "missing days")
    return passes


def camera(path, product, orbit, hashes):
    label, ld = read_label(path / (product + ".lbl"))
    xml, xd = read_label(path / (product + ".xml"))
    require(ld == hashes[product + ".lbl"] and xd == hashes[product + ".xml"], "label hash")
    root = ET.fromstring(xml)

    def tag(name):
        nodes = root.findall(".//{*}" + name)
        require(len(nodes) == 1, name)
        return nodes[0].text.strip()

    require(key(label, "PRODUCT_ID") == product and key(label, "ORBIT_NUMBER") == str(orbit)
            and key(label, "PRODUCT_VERSION_ID") == "v1.9", "NACL identification")
    for which in ("start", "stop", "preroll"):
        prefix = "LRO:" if which == "preroll" else ""
        utc = key(label, prefix + which.upper() + "_TIME")
        name = which + ("_time" if prefix else "_date_time")
        require(datetime.fromisoformat(utc + "Z") == datetime.fromisoformat(tag(name)), name)
        sclk = "spacecraft_clock_" + which + "_count"
        require(tag(sclk) == key(label, prefix + sclk.upper()), sclk)
    require(re.search(
        r'LINE_EXPOSURE_DURATION\s*=\s*[\d.]+\s+<ms>', label) and
        root.find(".//{*}line_exposure_duration").get("unit") == "ms", "line units")
    pds = Decimal(key(label, "LINE_EXPOSURE_DURATION"))
    precise = Decimal(tag("line_exposure_duration"))
    n = int(key(label, "LINES"))
    # End-to-end sensitivity of the duration term alone, not an image residual.
    drift_us = abs(pds - precise) * Decimal("1.0045") * (n - 1) * 1000
    return dict(orbit=orbit, start_utc=key(label, "START_TIME"), stop_utc=key(label, "STOP_TIME"),
                matched_utc_and_sclk=["preroll", "start", "stop"], lines=n,
                duration_ms_pds3=str(pds), duration_ms_xml=str(precise),
                duration_term_only_us=float(round(drift_us, 6)),
                label_sha256=ld, xml_sha256=xd)


def comments(path):
    # NAIF DAF header, then only the reserved comment area before the first summary.
    with path.open("rb") as stream:
        h = stream.read(1024)
        require(h.startswith((b"DAF/SPK", b"DAF/CK")) and
                h[88:96] in (b"LTL-IEEE", b"BIG-IEEE"), "DAF header")
        order = "<" if h[88:96] == b"LTL-IEEE" else ">"
        first = struct.unpack_from(order + "i", h, 76)[0]
        require(2 < first < 3000, "DAF comment boundary")
        raw = b"".join(stream.read(1024)[:1000] for _ in range(first - 2))
        require(b"\x04" in raw, "DAF comment end")
        return raw.split(b"\x04")[0].replace(b"\0", b"\n").decode("ascii").splitlines()


def audit(project):
    meta = project / "04_月球数据/lalt_orbit"
    cache = project / "local"
    base = cache / "lalt_orbit"
    plan = json.loads((meta / "plan.json").read_text(encoding="utf-8"))
    for name, value in dict(site=SITE, frame="MOON_ME_DE421", radius_m=1737400, metadata_only=True,
                            products=list(PAIR), orbits=list(PAIR.values()), main="grail + PDS3 time",
                            alternatives=["regular + PDS3 time", "grail + XML time"]).items():
        require(plan[name] == value, name)
    with (meta / "inputs.csv").open(encoding="utf-8-sig", newline="") as stream:
        hashes = {row["file"]: row["sha256"] for row in csv.DictReader(stream)}
    for file in (SCLK, IAK, "naif0012.tls", "moon_080317.tf", "lro_lroc_v20.ti"):
        data = (cache / "orbit" / file).read_bytes()
        require(sha256(data).hexdigest() == hashes[file], file)
        if file == IAK:
            require(re.search(rb"INS-85600_MULTIPLI_LINE_ERROR\s*=\s*\(\s*0\.0045\s*\)", data),
                    "NAC-L timing coefficient")
    traces = {}
    for file, tokens in {
        MAIN: ("Doppler and range", "Altimetric crossovers", "Version 05 orbits", "truncation degree of 600"),
        ALT: ("fdf29_2013047_2013048_n01.bsp",),
        BUS: ("moc42_2013047_2013048_v03.bc",),
        NAC: ("soc31_2013047_2013048_v07.bc", "loess"),
    }.items():
        lines = comments(base / file)
        hits = {token: next(i for i, line in enumerate(lines, 1) if token in line) for token in tokens}
        traces[file] = dict(manifest_sha256=hashes[file], first_comment_lines=hits)
    return dict(site=SITE, source=TS, passes=time_groups(meta, cache),
                cameras={p: camera(base, p, o, hashes) for p, o in PAIR.items()},
                kernel_metadata=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Project root with E007 metadata and label cache")
    parser.add_argument("--emit", action="store_true", help="print only the aggregate JSON")
    args = parser.parse_args()
    result = audit(args.project)
    if args.emit:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        expected = Path(__file__).with_name("metadata.json")
        require(result == json.loads(expected.read_text(encoding="utf-8")), "metadata drift")
        print("PASS E007 DARTS and LROC labels, time keys and kernel comments. OD arc IDs unknown.")
