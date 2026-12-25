"""One serial E014 session. Charge a request before transmission, including retries."""
import contextlib
import json
import os
import time
from xml.etree import ElementTree as ET
from urllib.parse import urlsplit

from gate import locked
from reference import CACHE, PIDS, PLAN, check

NAIF = "https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/"
TABLE = NAIF+"index/checksum.tab"
CDR = ("https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/"
       "lroc/lro-l-lroc-3-cdr/LROLRC_1014/DATA/ESM/2013015/NAC/")
TOTAL = 5064*(1+2*52224)
BUDGET = PLAN["transfer"]["strict_upper_bytes"]
LEDGER = CACHE/"charges.jsonl"


def xml_geometry(pid):
    check(pid in PIDS, "unknown product")
    root = ET.parse(CACHE/(pid+".xml")).getroot()
    check(root.findtext(".//{*}file_name") == pid+".IMG"
          and root.findtext(".//{*}Header/{*}object_length") == "5064"
          and root.findtext(".//{*}Array_2D_Image/{*}offset") == "5064"
          and root.findtext(".//{*}file_size") == str(TOTAL), "header boundary")
    return root


def charges():
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="ascii").splitlines()]


def log(**detail):
    with LEDGER.open("a", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(detail)+"\n")


@contextlib.contextmanager
def session():
    import requests
    locked()
    CACHE.mkdir(parents=True, exist_ok=True)
    check(not CACHE.is_symlink() and not CACHE.is_junction(), "linked cache")
    token = CACHE/"serial.lock"
    with token.open("x", encoding="ascii") as f:
        f.write(str(os.getpid()))
    try:
        with requests.Session() as s:
            yield s
    finally:
        token.unlink()


def request(s, url, limit, start=None, size=None):
    """Only metadata and kernels. Only the two exact authorized IMG header slices."""
    host = urlsplit(url)
    check(host.scheme == "https" and host.hostname in ("naif.jpl.nasa.gov", "pds.mcp.nasa.gov",
          "pds-geosciences.wustl.edu", "pds.lroc.im-ldi.com") and not host.query and not host.fragment,
          "outside public PDS sources")
    ext = url.rsplit(".", 1)[-1]
    check(ext in ("IMG", "xml", "lbl", "tab", "bc", "bsp", "tsc", "tls", "bpc", "tpc", "ti", "tf"),
          "unexpected format")
    if ext == "IMG":
        pid = url.split("/")[-1][:-4]
        xml_geometry(pid)
        check(size == TOTAL and (start, limit) in ((0, 2048), (2048, 3016)), "forbidden IMG range")
        if start:
            validate_head((CACHE/(pid+".head")).read_bytes(), pid)
    check(0 < limit <= 16*1024**2, "request length")
    # Leave room for response headers, transport failure and interrupted execution.
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        span = f"{start}-{start+limit-1}"
        headers["Range"] = "bytes="+span
    for i in range(3):
        time.sleep(1.55+3*i)
        account = charges()
        reserved = limit+65536
        check(sum(e.get("charge", 0) for e in account)+reserved < BUDGET, "budget exhausted")
        log(url=url, start=start, limit=limit, charge=reserved, time=time.time())
        status = 0
        try:
            with s.get(url, stream=True, timeout=(15, 70), allow_redirects=False, headers=headers) as r:
                status = r.status_code
                if status in (429, 502, 503, 504):
                    raise OSError("temporary response")
                check(r.headers.get("Content-Encoding", "identity") == "identity", "unexpected encoding")
                if start is None:
                    check(status == 200 and ext != "IMG", f"HTTP {status} {url}")
                else:
                    actual = r.headers.get("Content-Range", "")
                    if size is None:
                        check(ext == "bc" and start == 0 and limit == 1024, "invalid length probe")
                        size = int(actual.split("/")[-1])
                        check(1024 < size < 650000000 and not size % 1024, "CK length")
                    check(status == 206 and actual == f"bytes {span}/{size}", f"bad range {status} {actual}")
                n = int(r.headers.get("Content-Length", limit))
                check(0 < n <= limit and (start is None or n == limit), "unexpected response length")
                buf = r.raw.read(n)
                if (start is not None or "Content-Length" in r.headers) and len(buf) != n:
                    raise OSError("truncated")
                log(status=status, read=len(buf), end=time.time())
                if ext == "bc" and start == 0 and limit == 1024:
                    return buf, size
                return buf
        except ValueError:
            log(status=status, refused=True, end=time.time())
            raise
        except Exception as exc:
            log(status=status, failed=type(exc).__name__, end=time.time())
            if i == 2:
                raise


def validate_head(buf, pid):
    import re
    check(len(buf) == 2048 and buf.startswith(b"PDS_VERSION_ID"), "bad PDS3 prefix")
    fields = {k: v.strip().strip('"') for k, v in re.findall(
        r"^[ \t]*([A-Z0-9_:^]+)[ \t]*=[ \t]*(.+)$", buf.decode("ascii"), re.M)}
    for k, v in {"RECORD_BYTES": "5064", "LABEL_RECORDS": "1", "^IMAGE": "2",
                 "PRODUCT_ID": pid}.items():
        check(fields.get(k) == v, "forbidden second segment "+k)


def archive(s):
    path = CACHE/"checksum.tab"
    if not path.exists():
        buf = request(s, TABLE, 1048576)
        check(b"data/ck/" in buf, "not NAIF metadata")
        path.write_bytes(buf)
    return {f: h for h, f in (line.split() for line in path.read_text(encoding="ascii").splitlines()
                             if line.strip())}


if __name__ == "__main__":
    with session() as s:
        print([path for path in archive(s) if path.startswith("data/ck/lrosc_20130")][:14])
