"""E020 independent replay of the published metadata chain. No private cache or packet reads."""
from collections import defaultdict
from fractions import Fraction
import json

from identity import (C, P, ORBIT, HERE, digest, need, blob, table)
from ledger import TOKEN, GAP_NS, ARCHIVE_CAP, CAP, version
from pipeline import AREA, PRECEDING, inputs_from_git, bind, encoded

FINAL = ("5954b7021d2d39a39b1c01fee380a2941a0a0131",
         "b8ed05050de0c25d3def89059afb622c8975cf3b48caaf16ef01c2c6a07b3fd6")


def frozen(rev,name):
    raw=blob(rev,AREA+name)
    need(raw==(HERE/name).read_bytes().replace(b"\r\n",b"\n"),"different public table "+name)
    return raw


def level(key):
    rev,name,sha=PRECEDING[key]
    raw=frozen(rev,name)
    need(digest(raw)==sha,"stage lock")
    lock=json.loads(raw)
    for path,token in lock.get("outputs",{}).items():
        need(digest(frozen(rev,path))==token,"registered table")
    return rev,lock


def requests(rows,start,status):
    for i,row in enumerate(rows,start):
        need(int(row["attempt"])==i and int(row["status"])==status and int(row["charge"])>0
             and (row["min_gap_ms"]=="" if i==1 else int(row["min_gap_ms"])*1_000_000>=GAP_NS),
             "request ledger")
    return sum(int(row["charge"]) for row in rows)


def validate_projection():
    spots,windows,products,expected=bind(inputs_from_git())
    rev,source=level("bind")
    need(frozen(rev,"binding.json")==expected["binding.json"],"source change")
    meta,info=level("metadata")
    need(info["inputs"]==digest(expected["binding.json"]),"metadata source")
    meta_rows=table(frozen(meta,"metadata_requests.csv"))
    meta_bytes=requests(meta_rows,1,200)
    need(len(meta_rows)==14 and meta_bytes==info["charged"] and
         (meta_rows[0]["url"],int(meta_rows[0]["charge"]),meta_rows[0]["sha256"])==
         (P.FORMAT,*P.PINS[P.FORMAT]),"metadata text ledger")
    rev,status=level("scan")
    queries=table(frozen(rev,"scan_requests.csv"))
    query_bytes=requests(queries,15,206)
    need(query_bytes==info["scan_bytes"] and meta_bytes+query_bytes==status["charged"]<=CAP,
         "charged bytes")
    maps=table(frozen(rev,"matches.csv"))
    points={p.key:p for w in windows for p in w.points}
    found=defaultdict(list)
    physical=set()
    by_site={}
    for s,m in zip(spots,maps,strict=True):
        p=points.pop(tuple(map(int,s["clock_key"].split("/"))))
        r=int(m["record"])
        need(m["clock_key"]==s["clock_key"] and m["local_id"]==s["local_id"]
             and m["window"]==s["window"] and m["key"]==f"{p.orbit}/{r}/{p.spot}"
             and int(m["orbit"])==p.orbit and int(m["spot"])==p.spot and m["key"] not in physical,
             "public bijection")
        physical.add(m["key"])
        by_site.setdefault(p.site,[]).append((r,int(m["record_in_window_0"])))
        found[p.orbit].append(C.Match(p,r,int(m["flag_u32"]),int(m["off_u16"])))
    need(not points and len(physical)==3374,"public cardinality")
    tracks=C.frames(windows)
    spans,versions={},{}
    for o,scan,q,label in zip(ORBIT,table(frozen(meta,"scans.csv")),queries,meta_rows[1:],strict=True):
        p=products[o]
        need((label["url"],label["sha256"],label["charge"])==
             (p.url("lbl"),scan["label_sha256"],scan["label_bytes"]) and scan["label_url"]==label["url"]
             and scan["product"]==p.name and int(scan["orbit"])==o and scan["version"]=="V1.04"
             and P.utc(scan["product_start"])==p.start and P.utc(scan["product_stop"])==p.stop,
             "label binding")
        fs=tracks[o]
        dt=fs[min(fs)][0].utc-p.start
        a=Fraction(86400*dt.days+dt.seconds)+Fraction(dt.microseconds,10**6)
        w=Fraction(max(fs)-min(fs),C.HZ)
        span=C.Span(o,p.name,int(scan["product_records"]),int(28*a)-639,int(28*(a+w))+140)
        need(span.first==int(scan["scan_first_record"]) and span.last==int(scan["scan_last_record"])
             and span.rows*256==int(scan["file_bytes"]) and span.count*256==int(scan["scan_bytes"])
             and int(q["orbit"])==o and q["url"]==p.url("dat") and int(q["charge"])==span.count*256
             and span.byte_range==tuple(int(q[k]) for k in ("byte_start","byte_end"))
             ==tuple(int(scan[k]) for k in ("byte_start","byte_end")), "query extent")
        ordered=sorted(found[o],key=lambda m:m.point.key)
        need(digest(encoded(ordered))==q["projected_sha256"],"permission-only digest")
        version(q["etag"],q["last_modified"])
        spans[o]=span
        versions[o]=(q["etag"],q["last_modified"])
    plan=C.seal_plan(windows,spans,[m for o in ORBIT for m in found[o]])
    names=set()
    rows=table(frozen(rev,"archive_plan.csv"))
    for w,line,j in zip(windows,table(frozen(rev,"windows.csv")),rows,strict=True):
        s=plan[w.site]
        a,b=s.byte_range
        need(j["file"]==w.site+".bin" and j["file"] not in names and j["url"]==products[w.orbit].url("dat")
             and all(s.first+offset==r for r,offset in by_site[w.site])
             and int(line["frames"])==w.count and int(line["spots"])==len(w.points)
             and int(j["file_bytes"])==s.rows*256
             and (j["etag"],j["last_modified"])==versions[s.orbit], "packet identity")
        for r in (line,j):
            need((r["window"],int(r["orbit"]),r["product"],int(r["first_record"]),int(r["last_record"]),
                  int(r["byte_start"]),int(r["byte_end"]),int(r["nbytes"]))==
                 (w.site,s.orbit,s.product,s.first,s.last,a,b,256*w.count),"packet geometry")
        names.add(j["file"])
    need(len(names)==364 and sum(int(x["nbytes"]) for x in rows)==226048,"packet inventory")
    return rows,meta_bytes+query_bytes


def verify():
    plan,used=validate_projection()
    need(FINAL is not None,"archive not yet bound")
    rev,token=FINAL
    raw=frozen(rev,"archive.json")
    need(digest(raw)==token,"archive lock")
    summary=json.loads(raw)
    for path,sha in summary["outputs"].items():
        need(digest(frozen(rev,path))==sha,"published file digest")
    responses=table(frozen(rev,"archive_requests.csv"))
    index=table(frozen(rev,"archive.csv"))
    billed=requests(responses,28,206)
    need(billed==summary["billed_archive"]==226048<=ARCHIVE_CAP
         and used==summary["billed_lookup"] and len(index)==summary["packets"]==364,"ledger totals")
    fields=("window","file","orbit","product","first_record","last_record","byte_start","byte_end","nbytes")
    for job,r,item in zip(plan,responses,index,strict=True):
        need(all(job[k]==item[k] for k in fields) and r["name"]==item["file"]
             and all(job[k]==r[k] for k in ("url","etag","last_modified"))
             and r["charge"]==job["nbytes"] and r["sha256"]==item["sha256"]
             and TOKEN.fullmatch(item["sha256"]),"packet receipt")
    need(len({x["sha256"] for x in index})==364,"duplicate packet digest")
    print("Public chain verified",len(index),used,billed)


if __name__=="__main__":
    verify()
