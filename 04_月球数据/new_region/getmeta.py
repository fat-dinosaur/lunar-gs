"""Serial metadata transport. Local untracked cache only. No full image bodies."""
from pathlib import Path
import hashlib
import json
import time
import requests
from screen import RAW, need

LOG = RAW/"requests.jsonl"
CAP = 300_000_000


def get(name, url, limit=3_000_000, span=None, project=None, force=False):
    RAW.mkdir(exist_ok=True)
    path = RAW/name
    if path.is_file() and not force:
        return path.read_bytes()
    logs = [json.loads(s) for s in LOG.read_text("utf8").splitlines()] if LOG.exists() else []
    quota = sum(r["charge"] for r in logs)
    if span:
        limit = span[1]-span[0]+1
    need(quota+limit < CAP, "network budget")
    if logs:
        time.sleep(max(0, 1.3+logs[-1]["end"]-time.time()))
    hdr = {"Accept-Encoding":"identity", "User-Agent":"LunarGeometryScreen/1.0 (metadata only)"}
    if span:
        hdr["Range"] = "bytes=%d-%d"%span
    need(url.startswith(("https://pds.", "https://data.lroc.", "https://pds-geosciences.",
                         "https://oderest.", "https://ode.", "https://naif.")), "endpoint")
    if url.lower().endswith((".img",".dat",".tif")):
        if url.lower().endswith(".dat"):
            need(url.startswith("https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/")
                 and span and span[0]>=0 and span[0]%256==0 and 0<limit<=256*2200 and limit%256==0
                 and project is not None, "RDR geometry projection only")
        else:
            need(url.lower().endswith(".img") and span in ((0, 2047), (2048, 5063)), "body blocked")
        if url.lower().endswith(".img") and span[0]:
            import re
            prefix = (RAW/(Path(url).stem+".head")).read_bytes()
            need(all(re.search(k+rb"\s*=\s*"+v+rb"\s", prefix) for k, v in [
                 (b"RECORD_BYTES", b"5064"), (b"LABEL_RECORDS", b"1"), (rb"\^IMAGE", b"2"),
                 (b"PRODUCT_ID", Path(url).stem.encode())]), "label boundary")
    rec = dict(name=name, url=url, charge=limit, span=span, status=0, started=time.time())
    try:
        with requests.get(url, headers=hdr, timeout=(10, 45), stream=True, allow_redirects=False) as r:
            rec["status"] = r.status_code
            rec["range"] = r.headers.get("Content-Range","")
            rec["type"] = r.headers.get("Content-Type","")
            need(r.status_code == (206 if span else 200), (name, r.status_code))
            if span:
                need(rec["range"].startswith("bytes %d-%d/"%span), rec)
            need(int(r.headers.get("Content-Length", 0)) <= limit, "body too big")
            if project is not None:
                data, size = project(r.raw, limit)
                need(size <= limit and (not span or size == limit), "projection count")
                rec["charge"] = size
            else:
                need(not url.lower().endswith((".csv",".tab")), "mixed tables require field projection")
                data = r.raw.read(limit if span else limit+1, decode_content=True)
                need(len(data) <= limit and (not span or len(data)==limit), "length")
                rec["charge"] = len(data)
                if span == (0, 2047):
                    need(data.startswith(b"PDS_VERSION") and b"END\r\n" not in data, "unexpected label")
            rec["digest"] = hashlib.sha256(data).hexdigest()
            path.write_bytes(data)
            return data
    finally:
        rec["end"] = time.time()
        with LOG.open("a", encoding="utf8") as f:
            f.write(json.dumps(rec)+"\n")
        print(name, rec["status"], "budget", quota+rec["charge"], flush=True)
