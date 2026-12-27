"""Restricted, repeatable range retrieval for the two E032 public NAC products."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CACHE=ROOT/"local/observations/E032"
sys.path.insert(0,str(HERE.parent))
from primary_reader.spec import FILE_BYTES,ARRAY_OFFSET,LINE_BYTES,PIDS,SCENES,require
from primary_reader.reader import _read
from primary_reader.verify import verify_records,verify_xml,fetch_xml
from primary_screen import plan_windows,grid

WINDOWS=range(-7,8)
CHUNKS=(512,701)


def digest(b):
    return sha256(b).hexdigest()


def encode(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("ascii")


def save(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    require(path==path.resolve(),"linked path")
    if path.exists():
        require(path.read_bytes()==b,"different file "+path.name)
        return
    with path.open("xb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())


def plan():
    from repeat_projection import build
    cameras=build("primary","A")
    boxes={k:plan_windows(k,cameras) for k in WINDOWS}
    require(sum(len(grid(k)) for k in WINDOWS)==188813,"height grid")
    return cameras,boxes


def whole_rows(boxes,pid):
    a=min(boxes[k][pid].line0 for k in WINDOWS)
    b=max(boxes[k][pid].line1 for k in WINDOWS)
    expected={PIDS[0]:(12696,19179),PIDS[1]:(12814,19164)}
    require((a,b)==expected[pid],"unreviewed row plan")
    return a,b


def remote(session,spec,lo,hi):
    import requests
    url=spec.img_url
    headers={"Range":f"bytes={lo}-{hi-1}","Accept-Encoding":"identity"}
    for attempt in range(3):
        try:
            with session.get(url,timeout=(12,60),stream=True,allow_redirects=False,headers=headers) as resp:
                require(resp.url==url and not resp.history,"redirect")
                if resp.status_code in (429,500,502,503,504) and attempt<2:
                    time.sleep(max(5*2**attempt,min(180,int(resp.headers.get("Retry-After","0")))))
                    continue
                h=resp.headers
                require(resp.status_code==206 and
                        h.get("Content-Range")==f"bytes {lo}-{hi-1}/{FILE_BYTES}" and
                        h.get("Content-Length")==str(hi-lo) and "Transfer-Encoding" not in h and
                        h.get("Content-Encoding","identity").lower()=="identity" and
                        not h.get("Content-Type","").lower().startswith("multipart/"),
                        "inexact range "+str(resp.status_code))
                require(h.get("ETag")=='"'+spec.declared_md5+'"' and h.get("Last-Modified"),
                        "unverified remote version")
                payload=b"".join(resp.iter_content(262144))
                require(len(payload)==hi-lo,"range size")
                return payload,dict(etag=h["ETag"],modified=h["Last-Modified"])
        except (requests.exceptions.Timeout,requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError):
            if attempt==2:
                raise
            time.sleep(3*2**attempt)


def fetch(spec,boxes,session):
    cache=CACHE/spec.pid
    a,b=whole_rows(boxes,spec.pid)
    header,version=remote(session,spec,0,ARRAY_OFFSET)
    require(digest(header)==spec.header_sha256,"wrong attached header")
    save(cache/"header.bin",header)
    save(cache/"version.json",encode(version))
    for m in CHUNKS:
        for start in range(a,b,m):
            end=min(start+m,b)
            name=cache/f"lines-{start}-{end}.bin"
            info=name.with_suffix(".json")
            lo,hi=(ARRAY_OFFSET+x*LINE_BYTES for x in (start,end))
            if info.exists():
                obj=json.loads(info.read_bytes())
                require(obj["version"]==version and obj["start"]==lo and obj["stop"]==hi
                        and name.stat().st_size==hi-lo and digest(name.read_bytes())==obj["sha256"],
                        "cache differs")
                continue
            payload,now=remote(session,spec,lo,hi)
            require(now==version,"object version changed")
            save(name,payload)
            save(info,encode(dict(version=version,start=lo,stop=hi,sha256=digest(payload))))
            print(spec.pid,"row partition",m,start,end,"verified",flush=True)
            time.sleep(.3)


def verified(pid,boxes):
    """Return one header and contiguous native rows. Independently read twice."""
    spec=SCENES[pid]
    path=CACHE/pid
    header=(path/"header.bin").read_bytes()
    require(digest(header)==spec.header_sha256,"wrong attached header")
    a,b=whole_rows(boxes,pid)
    version=json.loads((path/"version.json").read_bytes())
    require(version["etag"]=='"'+spec.declared_md5+'"' and version["modified"],"version")
    prior=None
    for m in CHUNKS:
        parts=[]
        for start in range(a,b,m):
            end=min(start+m,b)
            name=path/f"lines-{start}-{end}.bin"
            part=name.read_bytes()
            lo,hi=(ARRAY_OFFSET+x*LINE_BYTES for x in (start,end))
            require(len(part)==hi-lo and json.loads(name.with_suffix(".json").read_bytes())==
                    dict(version=version,start=lo,stop=hi,sha256=digest(part)),"range integrity")
            parts.append(part)
        data=b"".join(parts)
        require(len(data)==(b-a)*LINE_BYTES and (prior is None or prior==data),"disagreeing partitions")
        prior=data
    return header,ARRAY_OFFSET+a*LINE_BYTES,data,version


def getblock(pid,window,source):
    header,first,data,_=source
    def take(lo,hi):
        if lo==0 and hi==ARRAY_OFFSET:
            return header
        require(first<=lo<hi<=first+len(data),"range not in verified rows")
        return data[lo-first:hi-first]
    return _read(SCENES[pid],window,take,None)


def validate(boxes):
    images,labels=verify_records()
    receipts={}
    for pid in PIDS:
        spec=SCENES[pid]
        xml=(CACHE/pid/"label.xml").read_bytes()
        verify_xml(pid,xml,images,labels)
        header,first,data,version=verified(pid,boxes)
        receipts[pid]=dict(xml=spec.xml_url,source=spec.img_url,product_size=FILE_BYTES,
            xml_sha256=digest(xml),header_sha256=digest(header),declared_md5=spec.declared_md5,
            version=version,rows_sha256=digest(data),byte0=first,byte1=first+len(data),
            line_bounds=list(whole_rows(boxes,pid)),partition_rows=CHUNKS,
            scope="two reads of identical rows; full-file digest not computed")
    return receipts


def main(online):
    require(Path.cwd().resolve()==ROOT and CACHE.resolve()==CACHE,"run from root")
    _,boxes=plan()
    if online:
        import requests
        images,labels=verify_records()
        for pid in PIDS:
            data=fetch_xml(pid)
            verify_xml(pid,data,images,labels)
            save(CACHE/pid/"label.xml",data)
        with requests.Session() as session:
            for pid in PIDS:
                fetch(SCENES[pid],boxes,session)
    rec=validate(boxes)
    save(CACHE/"receipt.json",encode(rec))
    print("Verified both passes; unique image bytes",sum(x["byte1"]-x["byte0"] for x in rec.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online",action="store_true")
    main(parser.parse_args().online)
