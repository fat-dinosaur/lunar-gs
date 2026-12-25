"""按 NASA MCP PDS4 档案下载原始几何的 NAC CDR，可断点续传。"""
import argparse
import hashlib
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "local" / "imagery"
MCP = ("https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/"
       "pds4/lroc/lro-l-lroc-3-cdr/")
VIEW = "https://data.lroc.im-ldi.com/lroc/view_lroc/LRO-L-LROC-3-CDR-V1.0/"
PRIMARY = ("M150361817", "M150368601")
BACKUP = ("M1129340193", "M1129347305")
IDS = tuple(obs + frame for frame in ("RC", "LC") for obs in PRIMARY + BACKUP)
CHUNK = 128 * 1024


def url(pid):
    if pid not in IDS:
        raise ValueError(pid)
    base = "1006/DATA/SCI/2011022" if pid[:-2] in PRIMARY else "1016/DATA/ESM/2013205"
    return f"{MCP}LROLRC_{base}/NAC/{pid}.IMG"


def meta(session, source, path):
    if path.exists():
        return
    for attempt in range(6):
        try:
            r = session.get(source, timeout=(10, 30))
            r.raise_for_status()
            if r.status_code != 200 or path.stem.encode() not in r.content:
                raise ValueError(f"invalid metadata {path.name}")
            path.write_bytes(r.content)
            return
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def xml_info(path):
    root = ET.parse(path)
    file = root.find(".//{*}File")
    if file.findtext("{*}file_name") != path.stem + ".IMG":
        raise ValueError("PDS4 filename mismatch")
    return int(file.findtext("{*}file_size")), file.findtext("{*}md5_checksum")


def download(session, source, partial, size):
    """仅写入经 HTTP 206、Content-Range 和 Content-Length 验证的连续字节。"""
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"Oversized partial {partial}")
    failures = 0
    while offset < size:
        start = offset
        end = min(size, start + 32 * 1024**2) - 1
        h = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        try:
            with session.get(source, headers=h, stream=True, timeout=(10, 18)) as r:
                r.raise_for_status()
                if (r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                        or int(r.headers["Content-Length"]) != end + 1 - start):
                    raise ValueError(f"Unexpected byte range {r.headers.get('Content-Range')}")
                with partial.open("ab") as out:
                    for chunk in r.iter_content(CHUNK):
                        out.write(chunk)
                        offset += len(chunk)
                if offset != end + 1:
                    raise requests.ConnectionError("short read")
            failures = 0
            print(partial.name, offset, "/", size, flush=True)
        except requests.RequestException as exc:
            failures = failures + 1 if offset == start else 0
            if failures > 10:
                raise
            print(partial.name, offset, type(exc).__name__, "retry", flush=True)
            time.sleep(min(2 ** failures, 30))


def fetch(pid, metadata_only=False):
    image = DATA / f"{pid}.IMG"
    partial = DATA / f"{pid}.IMG.part"
    xml = DATA / f"{pid}.xml"
    source = url(pid)
    with requests.Session() as session:
        meta(session, source[:-3] + "xml", xml)
        meta(session, VIEW + pid, DATA / f"{pid}.html")
        size, expected = xml_info(xml)
        if metadata_only:
            return
        if not image.exists():
            download(session, source, partial, size)
        check = image if image.exists() else partial
        with check.open("rb") as f:
            actual = hashlib.file_digest(f, "md5").hexdigest()
        if check.stat().st_size != size or actual != expected:
            raise ValueError(f"NASA PDS4 MD5 mismatch {check.name}: {actual} != {expected}")
        if check == partial:
            partial.rename(image)
        print(pid, "PDS4 file MD5 OK", actual, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="包括 2013 年备用影像")
    parser.add_argument("--metadata-only", action="store_true", help="仅取 XML 和 LROC 观测页")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--ids", nargs="+", choices=IDS, help="仅处理指定产品号")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    products = args.ids or [pid for pid in IDS if args.all or pid[:-2] in PRIMARY]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda pid: fetch(pid, args.metadata_only), dict.fromkeys(products)))
