"""Serial metadata fetcher. Raw responses remain under ignored local/."""
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

import requests


CACHE = Path(__file__).resolve().parents[2] / "local/lalt_sites"
LOG = CACHE / "requests.jsonl"
BUDGET = 285_000_000
ODE = "https://oderest.rsl.wustl.edu/live2/"
JAXA = "https://data.darts.isas.jaxa.jp/pub/pds3/sln-l-lalt-4-topo-lgt-ts-v2.0/"
HOSTS = {"oderest.rsl.wustl.edu", "ode.rsl.wustl.edu", "data.darts.isas.jaxa.jp",
         "pds.mcp.nasa.gov", "data.lroc.im-ldi.com", "pds.lroc.im-ldi.com"}
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "LunarGeometryMetadataStudy/1.0",
                        "Accept-Encoding": "identity"})


def fetch(key, url, params=None, *, cap=2_000_000, coord=None):
    CACHE.mkdir(exist_ok=True, parents=True)
    if Path(key).name != key or key.startswith("."):
        raise ValueError("invalid cache name")
    url = requests.Request("GET", url, params=params).prepare().url
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in HOSTS:
        raise ValueError("unsupported host")
    if parsed.path.lower().endswith((".img", ".tif", ".cub", ".jp2", ".raw", ".dat")):
        raise ValueError("image or terrain products forbidden")
    headers = {}
    if parsed.path.lower().endswith(".tab") or coord is not None:
        if (not url.startswith(JAXA) or not parsed.path.endswith(".TAB")
                or coord is None or not isinstance(coord, int) or coord < 1):
            raise ValueError("forbidden table access")
        start = 162*coord + 10
        cap = 48
        headers = {"Range": f"bytes={start}-{start+47}"}
    file = CACHE / key
    history = [json.loads(line) for line in LOG.read_text().splitlines()] if LOG.exists() else []
    if file.exists():
        data = file.read_bytes()
        if not any(r["key"] == key and r["url"] == url and
                   r["sha256"] == hashlib.sha256(data).hexdigest() for r in history):
            raise RuntimeError("cache record mismatch")
        return data
    if history:
        time.sleep(max(0., 1.1+history[-1]["end"]-time.time()))
    used = sum(r["bytes"] for r in history)
    if cap+used > BUDGET:
        raise RuntimeError("metadata budget")
    status, chunks = None, []
    try:
        with SESSION.get(url, headers=headers, stream=True, timeout=(12, 45), allow_redirects=False) as resp:
            status = resp.status_code
            if coord is not None:
                cr = resp.headers.get("Content-Range", "")
                if (status != 206 or not cr.startswith(f"bytes {start}-{start+47}/")
                        or resp.headers.get("Content-Encoding", "identity").lower() != "identity"
                        or int(resp.headers.get("Content-Length", 48)) != 48):
                    raise RuntimeError(f"expected exact coordinate interval, got {status} {cr}")
            elif status != 200:
                raise RuntimeError(f"status {status}: {resp.headers.get('Location', '')}")
            if int(resp.headers.get("Content-Length", "0")) > cap:
                raise RuntimeError("length exceeds request cap")
            count = 0
            for ch in resp.iter_content(min(16384, cap)):
                chunks.append(ch)
                count += len(ch)
                if count > cap:
                    raise RuntimeError("stream exceeds request cap")
    finally:
        data = b"".join(chunks)
        event = dict(key=key, url=url, status=status, interval=headers.get("Range"), bytes=len(data),
                     sha256=hashlib.sha256(data).hexdigest(), end=time.time())
        with LOG.open("a", encoding="utf-8") as out:
            out.write(json.dumps(event)+"\n")
        print(key, status, len(data), used+len(data), flush=True)
    with file.open("xb") as out:
        out.write(data)
    return data
