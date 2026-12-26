"""Read only response headers for the six daily objects and four NAC files."""
import json
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from fetch import CACHE, SESSION, fetch
from positions import label


MIRROR = "https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/"


def nac_label(view):
    src = MIRROR+view["label"].split("V1.0/")[-1]
    data = fetch(view["id"]+".xml", src, cap=100_000)
    root = ET.fromstring(data)
    file = root.findtext(".//{*}file_name")
    if (file != view["id"]+".IMG" or view["date"] != root.findtext(".//{*}start_date_time")
            or view["orbit"] != root.findtext(".//{*}orbit_number")):
        raise ValueError("NAC label mismatch")
    return src.rsplit("/", 1)[0]+"/"+file


def metadata(url):
    key = CACHE / (urlsplit(url).path.split("/")[-1]+".head.json")
    if key.exists():
        return json.loads(key.read_text())
    time.sleep(1.2)
    # HEAD never consumes an image, topography or ranging record.
    with SESSION.head(url, allow_redirects=False, timeout=20) as resp:
        out = dict(url=url, status=resp.status_code, length=resp.headers.get("Content-Length"),
                   ranges=resp.headers.get("Accept-Ranges", ""), end=time.time())
        key.write_text(json.dumps(out))
        return out


if __name__ == "__main__":
    ranked = json.loads((CACHE/"fine.json").read_bytes())["ranked"]
    for site in (ranked[0], ranked[2]):
        for view in site["views"]:
            print(metadata(nac_label(view)), flush=True)
        for line in site["lines"][:3]:
            print(metadata(label(line["date"])[0]), flush=True)
