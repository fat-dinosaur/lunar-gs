"""Verify the registered pair only. --online requests exactly two external XML files."""
import argparse
import ast
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from primary_reader.spec import (ARRAY_OFFSET, CAMERA, FILE_BYTES, LINES, LINE_BYTES,
                                 PIDS, SAMPLES, SCALE, SPECIAL, VALID_MIN, require, scene)

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ORBIT = PARENT / "repeat_geometry"
# Check the code contract without running module-level cache loaders.
CODE = {
    "repeat_geometry/optics.py": "80fe67ffdd7ac01e595909d095d9e3f27342d83db87ce94643959cea8ad91025",
    "repeat_geometry/runtime.py": "7d6e7f0d2f949eaedb97788111a0ec7ff294a9a93179ccc3ddcad7092835fb0d",
    "repeat_projection/forward.py": "148ce8479e54dba53adaff7b760e3647f309fa29d1946d6c04b7462e129c552f",
    "repeat_projection/rays.py": "cfad8b56a0b372f8e3f23ce5998f0cc6b7a54152732a6cce72efbba963b01c80",
    "orbit/pushbroom.py": "fae6d99e6a6b0a9e9ee0164fae3f5a961eb9d5eba661104160a09eed0ab00fbb",
}


def definition(file, *names, **bindings):
    """Only pinned definitions; never import live scenes, fetchers, caches or SPICE."""
    raw = (PARENT/file).read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == CODE[file], "camera code changed: "+file)
    tree = ast.parse(raw, filename=file)
    nodes = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nodes[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nodes[node.targets[0].id] = node
    tree.body = [nodes[name] for name in names]
    env = dict(bindings, __name__=__name__)
    exec(compile(tree, file, "exec", dont_inherit=True), env)
    return env


def _selected(path):
    """The first two registered source blocks. Stop as soon as both are available."""
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.startswith('    "M188'):
                continue
            pid = line.split('"')[1]
            if pid not in PIDS:
                continue
            block = ["{"]
            for sub in f:
                if sub.startswith("    }"):
                    break
                block.append(sub)
            rows[pid] = json.loads("".join(block)+"}")
            if len(rows) == 2:
                break
    require(tuple(rows) == PIDS, "pinned source layout")
    return rows


def _pair_csv(name):
    rows = {}
    with (PARENT/"independent27"/name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["pid"] in PIDS:
                rows[row["pid"]] = row
            if len(rows) == 2:
                break
    require(tuple(rows) == PIDS, name)
    return rows


def snapshot(s):
    """Exact input expected by orbit/pushbroom.NAC from repeat_geometry.metadata."""
    return dict(PRODUCT_ID=s.pid, PRODUCT_VERSION_ID="v1.9", LINES=str(LINES),
                LINE_SAMPLES=str(SAMPLES), FRAME_ID="RIGHT", CROSSTRACK_SUMMING="1",
                LINE_EXPOSURE_DURATION=s.exposure_ms+" <ms>", START_TIME=s.start, STOP_TIME=s.stop,
                SPACECRAFT_CLOCK_START_COUNT=s.clock_start, SPACECRAFT_CLOCK_STOP_COUNT=s.clock_stop,
                **{"LRO:SPACECRAFT_CLOCK_PREROLL_COUNT": s.clock_pre})


def verify_records():
    products, headers = _pair_csv("products.csv"), _pair_csv("headers.csv")
    images = _selected(ORBIT/"sources.json")
    labels = _selected(ORBIT/"labels.json")
    with (ORBIT/"sources.json").open(encoding="utf-8") as f:
        for line in f:
            if '"primary": {' in line:
                break
        for line in f:
            if '"pids": [' in line:
                break
        order = [json.loads(next(f).strip().rstrip(",")) for _ in range(2)]
    require(tuple(order) == PIDS, "primary A order")
    for pid in PIDS:
        s, p, h, i, a = scene(pid), products[pid], headers[pid], images[pid], labels[pid]
        fields = dict(source_id=s.source_id, product_version="v1.9", processing="Calibrated",
                      orbit=str(s.orbit), start_utc=s.start, stop_utc=s.stop, clock_pre=s.clock_pre,
                      clock_start=s.clock_start, clock_stop=s.clock_stop, line_ms=s.exposure_ms,
                      data_type="SignedLSB2", lines=str(LINES), samples=str(SAMPLES), quality="0",
                      file_bytes=str(FILE_BYTES), img_md5_from_label=s.declared_md5,
                      xml_bytes=str(s.xml_bytes), xml_sha256=s.xml_sha256, xml=s.xml_url, img=s.img_url)
        for key, value in fields.items():
            require(p[key] == value, pid+" "+key)
        require(i["source"] == s.source_id and i["url"] == s.xml_url and i["sha256"] == s.xml_sha256
                and i["orbit"] == s.orbit and i["day"] == "2012101" and i["flight"] == "-X"
                and i["track"] == "D", "A geometry source")
        require(h["header_sha256"] == a["sha256"] == s.header_sha256 and
                int(h["exposure_code"]) == a["code"] == s.exposure_code and
                float(h["line_ms"]) == a["ms"] and abs(a["ms"]-float(s.exposure_ms)) <= 5.e-7
                and h["unit"] == "Scaled I/F" and h["bits"] == "16"
                and int(h["record_bytes"])*int(h["label_records"]) == int(h["header_bytes"]) == ARRAY_OFFSET
                and h["image_record"] == "2" and int(h["file_bytes"]) == FILE_BYTES, "attached summary")
    optics = definition("repeat_geometry/optics.py", "_OPTICS")["_OPTICS"]["RC"]
    require(optics == (-85610, CAMERA, -.007, 701.57, 1.83e-5, 2496.), "RC optics")
    runtime = definition("repeat_geometry/runtime.py", "CAL", "identifiers",
                         SOURCE={"sites": {"primary": {"pids": order}}}, require=require)
    require(tuple(runtime["identifiers"]("primary", "A")) == PIDS and
            runtime["CAL"] == dict(MULTIPLI_LINE_ERROR=.0045, ADDITIVE_LINE_ERROR=0.,
                                   ADDITIONAL_PREROLL=1024., CONSTANT_TIME_OFFSET=0.), "timer")
    return images, labels


def verify_xml(pid, data, images, labels):
    s = scene(pid)
    require(len(data) == s.xml_bytes and sha256(data).hexdigest() == s.xml_sha256, "XML identity")
    root = ET.fromstring(data)
    require(root.findtext(".//{*}logical_identifier") ==
            "urn:nasa:pds:lro-l-lroc-3-cdr:lrolrc_1011_data:nac."+pid.lower(), "LID")
    require(root.findtext(".//{*}product_type") == "CDR", "CDR")
    file = root.find("{*}File_Area_Observational")
    require(file.findtext("{*}File/{*}md5_checksum") == s.declared_md5, "declared IMG MD5")
    array = file.find("{*}Array_2D_Image")
    elements = array.find("{*}Element_Array")
    require(elements.findtext("{*}data_type") == "SignedLSB2" and
            elements.findtext("{*}unit") == "Scaled I/F" and
            float(elements.findtext("{*}scaling_factor")) == SCALE and
            float(elements.findtext("{*}value_offset", "0")) == 0., "encoding")
    codes = {node.tag.split("}")[-1]: int(node.text) for node in array.find("{*}Special_Constants")}
    require(codes == dict({name: val for val, name in SPECIAL.items()}, valid_minimum=VALID_MIN),
            "special values")
    for key, value in (("horizontal_display_axis", "Sample"), ("vertical_display_axis", "Line"),
                       ("horizontal_display_direction", "Left to Right"),
                       ("vertical_display_direction", "Top to Bottom")):
        require(root.findtext(".//{*}"+key) == value, key)
    require(ARRAY_OFFSET + LINES * LINE_BYTES == FILE_BYTES, "padding/stride")

    class Cache:
        def __truediv__(self, name):
            require(name == pid+".xml", "XML names")
            return BytesIO(data)

    # Run the actual pinned metadata() on in-memory XML. No live caches or model imports.
    runtime = definition("repeat_geometry/runtime.py", "metadata", ET=ET, require=require,
                         LABELS=labels, SOURCE={"images": images}, CACHE=Cache(),
                         digest=lambda stream: sha256(stream.getvalue()).hexdigest())
    require(runtime["metadata"](pid) == snapshot(s), "camera metadata differs")


def fetch_xml(pid):
    import requests
    s = scene(pid)
    with requests.get(s.xml_url, stream=True, timeout=(10, 20), allow_redirects=False,
                      headers={"Accept-Encoding": "identity"}) as resp:
        require(resp.status_code == 200 and resp.url == s.xml_url and not resp.history, "XML response")
        return resp.raw.read(s.xml_bytes+1, decode_content=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="verify only the two pinned XML labels")
    args = parser.parse_args()
    images, labels = verify_records()
    print("primary A public records and camera constants PASS")
    for i, pid in enumerate(PIDS):
        s = scene(pid)
        if args.online:
            if i:
                time.sleep(1.6)
            data = fetch_xml(pid)
            verify_xml(pid, data, images, labels)
            print(pid, "XML + camera metadata PASS", len(data), s.xml_sha256)
        drift = (labels[pid]["ms"] / float(s.exposure_ms) - 1) * (LINES+1024)
        print(pid, f"period_ms={s.period*1e3:.12f} rounded_clock_drift_lines={drift:+.8f}")


if __name__ == "__main__":
    main()
