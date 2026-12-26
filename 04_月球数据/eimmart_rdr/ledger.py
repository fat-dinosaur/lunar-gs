"""One ordered E020 response-body ledger. No standalone fetch or scientific decoder."""
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
import json
import os
import re
import time

from identity import LOCAL, ORBIT, P, C, digest, need

GAP_NS = 1_550_000_000
CAP, ARCHIVE_CAP = 30_000_000, 5_000_000
TOKEN = re.compile(r"[0-9a-f]{64}")
SITE = re.compile(r"[1-9]\d*-(?:0|[1-9]\d*)-[123]")
PATH = re.compile(re.escape(P.BASE)+r"data/lola_rdr/lro_[a-z0-9_]+/lolardr_[0-9]{9}\.(lbl|dat)")


@dataclass(frozen=True)
class Job:
    stage: str
    name: str
    url: str
    size: int
    span: C.Span | None = None
    etag: str = ""
    modified: str = ""

    def __post_init__(self):
        need(self.stage in ("metadata","scan","packets") and type(self.size) is int and self.size>0,
             "invalid transfer")
        if self.stage=="metadata":
            need(not (self.span or self.etag or self.modified)
                 and self.name==self.url.rsplit("/",1)[-1] and
                 ((self.url in P.PINS and self.size==P.PINS[self.url][0]) or
                  (PATH.fullmatch(self.url) and self.url.endswith(".lbl") and self.size==64000)),
                 "metadata allowlist")
            return
        s = self.span
        need(type(s) is C.Span and s.orbit in ORBIT and PATH.fullmatch(self.url)
             and self.url.endswith("/"+s.product.lower()+".dat") and self.size==s.count*C.FRAME,
             "product range")
        if self.stage=="scan":
            need(self.name==f"{s.orbit}.csv" and not self.etag and not self.modified, "projection name")
        else:
            need(self.name.endswith(".bin") and SITE.fullmatch(self.name[:-4]) and s.count<=3
                 and self.name.startswith(str(s.orbit)+"-") and self.name.endswith(f"-{s.count}.bin"),
                 "packet name")
            version(self.etag,self.modified)

    def spec(self):
        pair = list(self.span.byte_range) if self.span else None
        return dict(stage=self.stage,name=self.name,url=self.url,size=self.size,range=pair,
                    total=self.span.rows*256 if self.span else None,etag=self.etag,modified=self.modified)

    def headers(self):
        h = {"Accept-Encoding":"identity","User-Agent":"LunarRecordCustody/1.0"}
        if self.span:
            a,b = self.span.byte_range
            h["Range"] = f"bytes={a}-{b}"
            if self.stage=="packets":
                h["If-Match"]=self.etag
        return h


def version(etag,modified):
    need(re.fullmatch(r'"[^"\s,]+"',etag) and modified.endswith(" GMT")
         and parsedate_to_datetime(modified).utcoffset().total_seconds()==0, "product validator")


def decode(job,response,projector=None):
    """Caller supplies the only permissible mixed-stream consumer for a nominated orbit."""
    h = response.headers
    need(response.url==job.url and not response.history and
         h.get("Content-Encoding","identity").lower()=="identity" and
         "Transfer-Encoding" not in h and not h.get("Content-Type","").lower().startswith("multipart/"),
         "redirect or content encoding")
    if job.stage=="metadata":
        n = int(h.get("Content-Length",-1))
        need(response.status_code==200 and 0<n<=job.size and "Content-Range" not in h,"text headers")
        payload = response.raw.read(n+1,decode_content=False)
        need(type(payload) is bytes and len(payload)==n,"text length")
        if job.url in P.PINS:
            P.pin(job.url,payload)
        else:
            need(payload.isascii() and b"PDS_VERSION_ID" in payload, "not a label")
        return payload, n, "", ""
    P.check_range(response.status_code,h,job.span)
    etag,modified = h.get("ETag",""),h.get("Last-Modified","")
    version(etag,modified)
    if job.stage=="scan":
        need(callable(projector),"missing projection")
        data = projector(response.raw)
        need(type(data) is bytes and data.startswith(b"window,clock_key,record,flag_u32,off_u16\n"),
             "bad projection format")
        return data,job.size,etag,modified
    need(projector is None and (etag,modified)==(job.etag,job.modified),"changed object")
    body = response.raw.read(job.size+1,decode_content=False)
    need(type(body) is bytes and len(body)==job.size,"inexact packet")
    return body,job.size,etag,modified


def safe(path,root):
    need(root==root.resolve() and path.is_relative_to(root) and path==path.resolve()
         and ".." not in path.parts and not path.is_symlink() and not path.is_junction(),
         "redirected storage")
    if path.is_file():
        need(path.stat().st_nlink==1,"hard link")
    return path


def check_set(root,jobs,receipts):
    """Exact final set, size and hash. No field access. Journal is deliberately outside."""
    packets = safe(root/"packets",root)
    expected = {j.name:j for j in jobs}
    need(bool(expected) and len(expected)==len(jobs) and all(j.stage=="packets" for j in jobs)
         and {f.name for f in packets.iterdir()}==set(expected)==set(receipts), "packet set")
    for name,j in expected.items():
        file = safe(packets/name,root)
        need(file.is_file() and file.stat().st_size==j.size
             and digest(file.read_bytes())==receipts[name], "opaque file mismatch")


def replay(events):
    done,spent,previous = {}, [0,0], 0
    need(len(events)%2==0, "unpaired request; quarantine")
    for i in range(0,len(events),2):
        a,b = events[i:i+2]
        key = a["stage"],a["name"]
        bucket = int(a["stage"]=="packets")
        limit = (CAP,ARCHIVE_CAP)[bucket]
        charge = a["size"]+1
        need(key not in done and a["attempt"]==b["attempt"]==i//2+1
             and (a["phase"],b["phase"])==("begin","end") and a["reserve"]==charge
             and a["start_ns"]>=previous+GAP_NS and b["end_ns"]>=a["start_ns"]
             and spent[bucket]+charge<=limit,"order, pacing, repeat or budget")
        previous = b["end_ns"]
        if b.get("failure"):
            need(b["charge"]==charge, "unaccounted failure")
            spent[bucket]+=charge
            raise ValueError("recorded failure; do not retry without review")
        need(b["status"]==(200 if key[0]=="metadata" else 206) and TOKEN.fullmatch(b["sha256"])
             and 0<b["charge"]<=a["size"] and (key[0]=="metadata" or b["charge"]==a["size"]),
             "receipt")
        if key[0]!="metadata":
            version(b["etag"],b["modified"])
        spent[bucket]+=b["charge"]
        done[key]=a,b
    return done,spent,previous


class Book:
    """A stage must replay every earlier item, in order, before the first new request."""
    def __init__(self,stage=None):
        need(stage in (None,"metadata","scan","packets"),"stage")
        self.stage = stage
        self.root = safe(LOCAL,LOCAL)
        self.path = safe(self.root/"journal.jsonl",self.root)
        self.mutex = safe(self.root/"running.lock",self.root)
        self.session = None

    def __enter__(self):
        if self.stage:
            self.root.mkdir(parents=True,exist_ok=True)
            with self.mutex.open("xb") as f:
                f.write(str(os.getpid()).encode())
        try:
            events = [json.loads(line) for line in self.path.read_text("ascii").splitlines()] \
                if self.path.is_file() else []
            self.done,self.spent,self.previous = replay(events)
            self.order = list(self.done)
            self.seen = {}
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*_):
        if self.session is not None:
            self.session.close()
        if self.stage:
            self.mutex.unlink()

    def log(self,event):
        with self.path.open("a",encoding="ascii",newline="\n") as f:
            f.write(json.dumps(event,allow_nan=False)+"\n")
            f.flush()
            os.fsync(f.fileno())

    def take(self,job,projector=None):
        key = job.stage,job.name
        need(key not in self.seen,"duplicate job")
        target = safe(self.root/job.stage/job.name,self.root)
        partial = safe(self.root/"staging"/(job.name+".part"),self.root)
        if key in self.done:
            a,b = self.done[key]
            need(self.order[len(self.seen)]==key and all(a[k]==v for k,v in job.spec().items()),
                 "changed request")
            if not target.exists() and self.stage==job.stage and partial.is_file():
                need(digest(partial.read_bytes())==b["sha256"],"interrupted write")
                partial.rename(target)
            need(not partial.exists() and target.is_file(),"cache mismatch")
            data = target.read_bytes()
            need(digest(data)==b["sha256"] and
                 (job.stage=="scan" or len(data)==b["charge"]),"changed cached item")
            if job.stage=="packets":
                need((b["etag"],b["modified"])==(job.etag,job.modified),"cached version")
        else:
            need(self.stage==job.stage and len(self.seen)==len(self.done) and
                 not target.exists() and not partial.exists(),"unapproved, missing, or collision")
            bucket = int(job.stage=="packets")
            need(self.spent[bucket]+job.size+1<=(CAP,ARCHIVE_CAP)[bucket],"budget")
            target.parent.mkdir(parents=True,exist_ok=True)
            partial.parent.mkdir(parents=True,exist_ok=True)
            if self.session is None:
                import requests
                self.session = requests.Session()
            while time.time_ns()-self.previous<GAP_NS+40_000_000:
                time.sleep(max(.001,(self.previous+GAP_NS+40_000_000-time.time_ns())/1e9))
            idx = len(self.done)+1
            a = dict(phase="begin",attempt=idx,**job.spec(),reserve=job.size+1,start_ns=time.time_ns())
            self.log(a)
            b = dict(phase="end",attempt=idx,status=0,charge=job.size+1)
            try:
                with self.session.get(job.url,headers=job.headers(),timeout=(12,90),
                                      allow_redirects=False,stream=True) as r:
                    b["status"]=r.status_code
                    data,n,etag,modified = decode(job,r,projector)
                with partial.open("xb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                b.update(charge=n,sha256=digest(data),etag=etag,modified=modified)
            except BaseException as error:
                b.update(failure=type(error).__name__,charge=job.size+1)
                raise
            finally:
                self.previous=b["end_ns"]=time.time_ns()
                self.log(b)
            partial.rename(target)
            self.done[key]=a,b
            self.order.append(key)
            self.spent[bucket]+=n
            print(job.stage,job.name,n,flush=True)
        self.seen[key]=a,b
        return (None if job.stage=="packets" else data),b

    def rows(self,stage):
        last = None
        out = []
        for (kind,name),(a,b) in self.seen.items():
            gap = (a["start_ns"]-last)//1_000_000 if last else ""
            if kind==stage:
                out.append(dict(attempt=a["attempt"],name=name,url=a["url"],status=b["status"],
                                charge=b["charge"],min_gap_ms=gap,etag=b["etag"],
                                last_modified=b["modified"],sha256=b["sha256"]))
            last = b["end_ns"]
        return out
