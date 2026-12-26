"""E020 serial replay. No transport on import. Only frozen public inputs may start a stage."""
from collections import Counter
import json
import sys

from identity import (C, P, HERE, ORBIT, GEO, GDS_SHA, COUNTS, attach, blob, csv_bytes, digest,
                      freeze, js, need, nomination, table)
from ledger import Job, Book, check_set, CAP, ARCHIVE_CAP, GAP_NS
from official import fmt, validate_label, scan_line

# Concrete source locks are added only after authorized Git handoff.
SOURCE = ("0264d104793ae91ac2267c49bc2efc3d77757b03","04_月球数据/eimmart_clock/")
PRECEDING = {
    "scan":("2fdaa9edd68a0922575fe3c8edfec3c813989d5b","scan_lock.json",
             "def5ac190d75deeabcf8ff5b7eb4deb8c57034433563a5cf53a0b1f01104ce90"),
    "metadata":("5eca1963632fbfc2b37b5424eb32c4ddfdac427d","metadata_lock.json",
             "ecffe45b8ba60a3deb2e103d10cf7ea1bd067e06c8140279f7150234b202dfd5"),
    "bind":("15e09fcdd2c2b41cd0e548f1c4826ddb4f2039aa","binding.json",
             "b946e10ad5d6563bd61a83dd3e55199d96bb421b7dbb1961b6ccc11781ad8ccd"),
}
AREA = "04_月球数据/eimmart_rdr/"


def inputs_from_git():
    need(SOURCE is not None,"pending authorized public metadata")
    commit, prefix = SOURCE
    names = ("clock_flags.csv","clock_proof.json","locators.csv","index_proof.json")
    return {n:blob(commit,prefix+n) for n in names}


def bind(handoff):
    spots,centers,geometry = nomination()
    freeze(geometry)
    raw = geometry["geometry.json"]
    geo = json.loads(raw)
    requires = (("clock_proof.json","clock_flags.csv",GDS_SHA,3374),
                ("index_proof.json","locators.csv",P.PINS[P.INDEX][1],13))
    for proof,name,token,count in requires:
        summary = json.loads(handoff[proof])
        need(summary["commit"]==GEO and summary["geometry_sha256"]==digest(raw)
             and summary["source_sha256"]==token and summary["rows"]==count
             and summary["output_sha256"]==digest(handoff[name]), "public handoff mismatch")
    need(json.loads(handoff["clock_proof.json"])["keys_sha256_lf"]==geo["clock_sha256_lf"],
         "GDS order digest")
    index = json.loads(handoff["index_proof.json"])
    need(index["source_url"]==P.INDEX and index["source_bytes"]==P.PINS[P.INDEX][0],"index source")
    windows = attach(spots,centers,table(handoff["clock_flags.csv"]))
    products = {}
    for r in table(handoff["locators.csv"]):
        o = int(r["orbit"])
        url = r["label_url"]
        p = P.Product(o,url[len(P.BASE):-4],P.utc(r["start"]),P.utc(r["stop"]))
        need(p.url("lbl")==url and o not in products and p.start<p.stop,"locator identity")
        products[o]=p
    tracks = C.frames(windows)
    need(tuple(products)==ORBIT and len({p.name for p in products.values()})==13,"product set")
    for o,fs in tracks.items():
        covering = [p.orbit for p in products.values()
                    if p.start<=fs[min(fs)][0].utc<=fs[max(fs)][0].utc<=p.stop]
        need(covering==[o],"ambiguous time coverage")
    lock = dict(trial="E020",source_commit=GEO,geometry_sha256=digest(raw),
                handoff=SOURCE,inputs={k:digest(v) for k,v in handoff.items()},orbits=ORBIT,
                **COUNTS,labels=[p.url("lbl") for p in products.values()],
                lookup_cap=CAP,packet_cap=ARCHIVE_CAP,gap_ns=GAP_NS,
                planned_lookup_upper=P.PINS[P.FORMAT][0]+13*64000+geo["max_scan_bytes"]+27,
                packet_bytes=geo["packet_bytes"])
    need(lock["planned_lookup_upper"]<=CAP and lock["packet_bytes"]+364<=ARCHIVE_CAP, "batch budget")
    return spots,windows,products,{"binding.json":js(lock)}


def metadata(book,windows,products):
    raw,prior=fmt(book)
    freeze(prior)
    tracks=C.frames(windows)
    labels,rows={},[]
    for o,p in products.items():
        url=p.url("lbl")
        labels[o],_ = book.take(Job("metadata",url.rsplit("/",1)[1],url,64000))
        rows.append(validate_label(labels[o],p,tracks[o]))
    scans=P.scan_plan(windows,products,raw,labels)
    lines=[scan_line(r,tracks[r["orbit"]],scans[r["orbit"]]) for r in rows]
    receipts=book.rows("metadata")
    total=sum(s.count*256 for s in scans.values())
    used=sum(r["charge"] for r in receipts)
    need(len(receipts)==14 and 4201984<=total<=4205312 and used+total+13<=CAP,"metadata limits")
    out={"scans.csv":csv_bytes(lines),"metadata_requests.csv":csv_bytes(receipts)}
    out["metadata_lock.json"]=js(dict(trial="E020",site="EIMMARTA",side="RR",orbits=list(scans),
        origin="PDS RDR",records_one_based=True,record_bytes=256,frame=P.DE421,scan_bytes=total,
        charged=used,cap=CAP,rdr_read_at_registration=0,
        inputs=digest((HERE/"binding.json").read_bytes().replace(b"\r\n",b"\n")),
        outputs={k:digest(v) for k,v in out.items()}))
    return scans,out


def encoded(matches):
    return csv_bytes([dict(window=m.point.site,clock_key="/".join(map(str,m.point.key)),record=m.record,
                           flag_u32=m.flag_u32,off_u16=m.off_u16) for m in matches])


def projected(data,group,span):
    mapping={p.key:p for w in group for p in w.points}
    result=[]
    for r in table(data):
        key=tuple(map(int,r["clock_key"].split("/")))
        need(key in mapping and mapping[key].site==r["window"], "unlisted key")
        result.append(C.Match(mapping.pop(key),int(r["record"]),int(r["flag_u32"]),int(r["off_u16"])))
    need(not mapping and encoded(result)==data and
         [m.point.key for m in result]==sorted(m.point.key for m in result), "projection integrity")
    C.seal_plan(group,{span.orbit:span},result)
    return result


def plan_rows(spots,windows,plan,matches,jobs):
    keyed={m.point.key:m for m in matches}
    seen=set()
    rows=[]
    for x in spots:
        key=tuple(map(int,x["clock_key"].split("/")))
        m=keyed.pop(key)
        p=m.point
        physical=f"{p.orbit}/{m.record}/{p.spot}"
        s=plan[p.site]
        need(physical not in seen and x["window"]==p.site and
             x["local_id"]==f"{p.orbit}/{p.ordinal}/{p.spot}" and s.first<=m.record<=s.last,
             "mapping identity")
        seen.add(physical)
        rows.append(dict(key=physical,window=p.site,local_id=x["local_id"],clock_key=x["clock_key"],
                         orbit=p.orbit,record=m.record,spot=p.spot,record_in_window_0=m.record-s.first,
                         flag_u32=m.flag_u32,off_u16=m.off_u16))
    records={(m.point.orbit,m.record) for m in matches}
    need(not keyed and len(seen)==len(matches) and len(records)==sum(w.count for w in windows)
         and len({j.name for j in jobs})==len(windows), "missing or repeated frame")
    ranges,manifests=[],[]
    for w,j in zip(windows,jobs,strict=True):
        s=plan[w.site]
        a,b=s.byte_range
        need(s==j.span and w.count==s.count and j.name==w.site+".bin" and w.orbit==s.orbit
             and all((s.orbit,r) in records for r in range(s.first,s.last+1)), "window coverage")
        fields=dict(window=w.site,orbit=s.orbit,product=s.product,first_record=s.first,last_record=s.last,
                    byte_start=a,byte_end=b,nbytes=j.size)
        ranges.append(dict(**fields,frames=w.count,spots=len(w.points)))
        manifests.append(dict(**fields,file=j.name,file_bytes=s.rows*256,url=j.url,
                              etag=j.etag,last_modified=j.modified))
    return {"matches.csv":csv_bytes(rows),"windows.csv":csv_bytes(ranges),
            "archive_plan.csv":csv_bytes(manifests)}


def scan(book,spots,windows,products,spans):
    matches,versions=[],{}
    for o in ORBIT:
        group=tuple(w for w in windows if w.orbit==o)
        s=spans[o]
        url=products[o].url("dat")
        job=Job("scan",f"{o}.csv",url,256*s.count,s)
        data,r=book.take(job,lambda stream:encoded(C.project(stream,s,group)))
        versions[o]=r["etag"],r["modified"]
        matches.extend(projected(data,group,s))
    plan=C.seal_plan(windows,spans,matches)
    jobs=[]
    for w in windows:
        s=plan[w.site]
        jobs.append(Job("packets",w.site+".bin",products[w.orbit].url("dat"),s.count*256,s,
                        *versions[w.orbit]))
    need(len(jobs)==364 and sum(j.size for j in jobs)==226048 and len(matches)==3374,"archive inventory")
    out=plan_rows(spots,windows,plan,matches,jobs)
    receipts=book.rows("scan")
    need(len(receipts)==13,"scan receipts")
    for row,o in zip(receipts,ORBIT,strict=True):
        row["orbit"]=o
        row["byte_start"],row["byte_end"]=spans[o].byte_range
        row["projected_sha256"]=row.pop("sha256")
        row["name"]=f"{o}.csv"
    out["scan_requests.csv"]=csv_bytes(receipts)
    out["scan_lock.json"]=js(dict(trial="E020",site="EIMMARTA",side="RR",orbits=ORBIT,**COUNTS,
        windows_by_frames=dict(sorted(Counter(w.count for w in windows).items())),
        charged=book.spent[0],record_origin=1,spot_origin=1,byte_origin=0,mask="0x4ff",
        admitted=len(matches),mixed_segments_saved=0,planned_archive_bytes=226048,
        outputs={k:digest(v) for k,v in out.items()}))
    return jobs,out


def packets(book,jobs):
    need(sum(j.size+1 for j in jobs)<=ARCHIVE_CAP,"packet batch limit")
    area=book.root/"packets"
    if area.exists():
        from ledger import safe
        safe(area,book.root)
        need({p.name for p in area.iterdir()}<={k[1] for k in book.done if k[0]=="packets"},
             "unexpected packet directory contents")
    records,hashes=[],{}
    for j in jobs:
        payload,b=book.take(j)
        need(payload is None,"unexpected content")
        s=j.span
        a,z=s.byte_range
        hashes[j.name]=b["sha256"]
        records.append(dict(window=j.name[:-4],file=j.name,orbit=s.orbit,product=s.product,
                   first_record=s.first,last_record=s.last,byte_start=a,byte_end=z,nbytes=j.size,
                   sha256=b["sha256"]))
    need(len(jobs)==len(hashes)==364 and book.done.keys()==book.seen.keys(),"final inventory")
    check_set(book.root,jobs,hashes)
    out={"archive.csv":csv_bytes(records),"archive_requests.csv":csv_bytes(book.rows("packets"))}
    out["archive.json"]=js(dict(trial="E020",site="EIMMARTA",orbits=ORBIT,**COUNTS,packets=len(jobs),
                                packet_bytes=sum(j.size for j in jobs),billed_archive=book.spent[1],
                                billed_lookup=book.spent[0],scientific_decode=False,
                                score_authorized=False,outputs={k:digest(v) for k,v in out.items()}))
    return out


def check_previous(stage,out):
    commit,entry,token=PRECEDING[stage]
    need(digest(out[entry])==token and
         all(blob(commit,AREA+k)==v for k,v in out.items()),"prerequisite commit or digest")


def run(stage,create=False):
    sequence=["bind","metadata","scan","packets"]
    need(stage in sequence,"stage")
    spots,windows,products,out=bind(inputs_from_git())
    with Book(stage if create and stage!="bind" else None) as book:
        for current in sequence:
            if current=="metadata":
                spans,out=metadata(book,windows,products)
            if current=="scan":
                jobs,out=scan(book,spots,windows,products,spans)
            if current=="packets":
                out=packets(book,jobs)
            freeze(out,create and current==stage)
            if current==stage:
                return
            check_previous(current,out)


if __name__=="__main__":
    need(len(sys.argv) in (2,3) and sys.argv[2:] in ([],["--acquire"]),"mode")
    run(sys.argv[1],bool(sys.argv[2:]))
