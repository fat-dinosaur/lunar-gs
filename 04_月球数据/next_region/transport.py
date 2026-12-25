"""E014 serial only. Public catalog slices, textual metadata, GDS fixed projection."""
from screen import HERE, RAW, need
import csv
import hashlib
import json
import re
import requests
import time
from pathlib import Path
from urllib.parse import urlsplit

LOG = RAW/"requests.jsonl"
CAP = 600_000_000
S = requests.Session()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory():
    with (HERE.parent/"new_region/sources.csv").open(encoding="ascii") as f:
        return {r["file"]:r for r in csv.DictReader(f)
                if r["file"] in ("NAC_DTMS.end","NAC_DTMS.compressed","NAC_IFPASP_DEMS.end",
                                 "NAC_IFPASP_DEMS.compressed","lro_v68.nrb")}


def history():
    return [json.loads(s) for s in LOG.read_text("utf8").splitlines()] if LOG.is_file() else []


def gate(name,url,span,project):
    info = urlsplit(url)
    need(info.scheme=="https" and name==Path(name).name and not (RAW/name).is_symlink(),"identity")
    path = info.path
    if name in inventory():
        item=inventory()[name]
        need(url==item["url"] and span==((int(item["first"]),int(item["last"])) if name.endswith(
             (".end",".compressed")) else None),"catalog range")
    elif info.netloc in ("pds.mcp.nasa.gov","pds.lroc.im-ldi.com"):
        need(re.fullmatch(r".*/LROLRC_1\d+/DATA/[^/]+/\d{7}/NAC/M\d+[LR]C\.IMG",path)
             and span in ((0,2047),(2048,5063)), "attached label only")
        if span[0]:
            pid=Path(path).stem
            prefix=(RAW/(pid+".head")).read_bytes()
            for key,val in [(b"RECORD_BYTES",b"5064"),(b"LABEL_RECORDS",b"1"),(rb"\^IMAGE",b"2"),
                            (b"PRODUCT_ID",pid.encode())]:
                need(re.search(key+rb"\s*=\s*"+val+rb"\s",prefix),"label boundary")
    elif info.netloc in ("data.lroc.im-ldi.com","data.lroc.imldi.com"):
        need(re.fullmatch(r"/lroc/view_lroc/LRO-L-LROC-3-CDR-V1.0/M\d+[LR]C",path)
             and name.endswith(".html") and not span,"catalog page")
    elif info.netloc=="oderest.rsl.wustl.edu":
        need(span is None and ((path=="/livegds/" and name.endswith(".xml") and
             (info.query.startswith("query=lolardr&results=v&") or re.fullmatch(r"jobid=\d+",info.query)))
             or (path.startswith("/output/") and (path.endswith("_pts_csv.lbl") or
             (path.endswith("_pts_csv.csv") and project is not None)))),"metadata only")
    else:
        raise ValueError("unlisted source")


def get(name,url,limit=40000,span=None,project=None,force=False):
    RAW.mkdir(exist_ok=True)
    need(RAW.resolve()==RAW,"cache link")
    gate(name,url,span,project)
    path=RAW/name
    if path.is_file() and not force:
        return path.read_bytes()
    logs=history()
    if span:
        limit=span[1]-span[0]+1
    used=sum(e["charge"] for e in logs)
    need(used+limit<CAP,"network cap")
    if logs:
        time.sleep(max(0.,1.35+logs[-1]["end"]-time.time()))
    hdr={"Accept-Encoding":"identity","User-Agent":"LunarGeometryScreen/1.1 (catalog only)"}
    if span:
        hdr["Range"]="bytes=%d-%d"%span
    log=dict(name=name,url=url,span=span,charge=limit,status=0,start=time.time())
    try:
        with S.get(url,stream=True,headers=hdr,timeout=(10,45),allow_redirects=False) as r:
            log["status"]=r.status_code
            log["range"]=r.headers.get("Content-Range","")
            if r.status_code!=(206 if span else 200):
                log["charge"]=0
                raise ValueError("HTTP "+str(r.status_code))
            if span:
                need(log["range"].startswith("bytes %d-%d/"%span),"range mismatch")
            need(r.headers.get("Content-Encoding","identity")=="identity","encoded response")
            length=int(r.headers.get("Content-Length",0))
            need(length<=limit,"oversize")
            if project:
                raw,size=project(r.raw,limit)
            else:
                raw=r.raw.read(limit if span else limit+1,decode_content=False)
                size=len(raw)
            need(0<size<=limit and (not length or size==length) and (not span or size==limit),"size")
            log["charge"]=size
            if span==(0,2047):
                need(raw.startswith(b"PDS_VERSION") and b"END\r\n" not in raw,"label header")
            log["digest"]=digest(raw)
            path.write_bytes(raw)
            return raw
    except Exception as err:
        log["issue"]=type(err).__name__
        raise
    finally:
        log["end"]=time.time()
        with LOG.open("a",encoding="utf8") as f:
            print(json.dumps(log),file=f)
        print(name,log["status"],used+log["charge"],flush=True)


def bootstrap():
    for name,row in inventory().items():
        try:
            raw=get(name,row["url"],int(row["last"])+1,span=None if name.endswith(".nrb")
                    else (int(row["first"]),int(row["last"])))
            need(digest(raw)==row["sha256"],"catalog snapshot changed")
        except (requests.RequestException,ValueError) as exc:
            # Only these five published, pinned metadata objects. Never load science archives.
            f=HERE.parents[3]/row["cache"]/name
            need(f.is_file() and not f.is_symlink(),"pinned catalog missing")
            raw=f.read_bytes()
            need(digest(raw)==row["sha256"],"different snapshot")
            (RAW/name).write_bytes(raw)
            with (RAW/"fallback.txt").open("a",encoding="ascii") as fp:
                print(name,type(exc).__name__,file=fp)


if __name__=="__main__":
    bootstrap()
