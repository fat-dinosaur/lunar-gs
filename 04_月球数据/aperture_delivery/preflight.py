"""E022. Check public metadata, raw journal text and the complete names/lengths in memory."""
import csv
import json
import re
from io import StringIO
from . import source
from .source import need, digest, ORBIT

PLAN = "c9f0551d3b90a9d257da46e933cde8c037b45885e32aeceb94ae421b8b4e6724"
LEDGERS = {
    "metadata":"11ddd501d15ed18a178673e6946a45df3524a503a1a4f9e715a78c44e1e2e9b6",
    "scan":"54de2f099e003c018c9bd7f94674ac5e4883abf0764317aaa04a4a26cabd0975",
    "packets":"4389044fb8320617a3d39e724c3dfebeb7444a965ac2a822d279dac699293389",
}
PLAN_FIELDS = "window,orbit,product,first_record,last_record,byte_start,byte_end,nbytes,file,file_bytes,url,etag,last_modified"
BEGIN = set("phase attempt stage name url size range total etag modified reserve start_ns".split())
END = set("phase attempt status charge sha256 etag modified end_ns".split())


def token(value):
    need(type(value) is str and re.fullmatch(r"[a-f0-9]{64}",value) and value!="0"*64,"digest")
    return value


def fingerprint(obj):
    """SHA-256 of compact sorted-key UTF-8 JSON without a terminal newline."""
    return digest(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,
                             separators=(",",":")).encode("utf8"))


def expected_prereg():
    return dict(trial="E022",source_trial="E020",site="EIMMARTA",side="RR",
                geometry_commit=source.GEOMETRY,custody_commit=source.CUSTODY_COMMIT,
                sha256_lf=source.HORIZONTAL|source.CUSTODY,
                manifest_sha256_lf=PLAN,ledger_sha256_lf=LEDGERS.copy())


def pairs(items):
    out=dict(items)
    need(len(items)==len(out),"duplicate_json_key")
    return out


def parsed(data,header,sha):
    need(type(data) is bytes and 0<len(data)<8_000_000 and digest(data)==sha and
         data.isascii() and data.startswith(header.encode()+b"\n") and data.endswith(b"\n")
         and b"\r" not in data and b"\n\n" not in data,"table_pin")
    rows=list(csv.DictReader(StringIO(data.decode("ascii")),strict=True))
    need(all(None not in r and None not in r.values() for r in rows),"table_shape")
    return rows


def csv_digest(rows):
    f=StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return digest(f.getvalue().encode("ascii"))


def check_ledger(raw,plan,archive):
    """Rebuild the E020 public CSV rows. Neither the journal nor the manifest is a packet."""
    need(type(raw) is bytes and 0<len(raw)<2_000_000 and raw.isascii() and
         raw.endswith(b"\n") and b"\r" not in raw, "journal_shape")
    lines=raw.splitlines()
    need(len(lines)==782 and len(plan)==len(archive)==364,"journal_count")
    groups={"metadata":[],"scan":[],"packets":[]}
    versions={}
    previous=0
    spent=[0,0]
    for idx in range(391):
        a,b=[json.loads(line,object_pairs_hook=pairs) for line in lines[2*idx:2*idx+2]]
        stage="metadata" if idx<14 else ("scan" if idx<27 else "packets")
        need(type(a) is dict and type(b) is dict and a.keys()==BEGIN and b.keys()==END
             and all(type(a[k]) is int for k in ("attempt","size","reserve","start_ns"))
             and all(type(b[k]) is int for k in ("attempt","charge","status","end_ns"))
             and all(type(a[k]) is str for k in ("stage","name","url","etag","modified"))
             and all(type(b[k]) is str for k in ("etag","modified"))
             and a["stage"]==stage and (a["phase"],b["phase"])==("begin","end")
             and a["attempt"]==b["attempt"]==idx+1 and a["size"]+1==a["reserve"]
             and 0<b["charge"]<=a["size"] and a["start_ns"]<=b["end_ns"]
             and a["start_ns"]-previous>=1_550_000_000,"journal_order")
        bucket=int(stage=="packets")
        need(spent[bucket]+a["reserve"]<=(30_000_000,5_000_000)[bucket],"journal_reserve")
        spent[bucket]+=b["charge"]
        gap=(a["start_ns"]-previous)//1_000_000 if idx else ""
        previous=b["end_ns"]
        row=dict(attempt=idx+1,name=a["name"],url=a["url"],status=b["status"],
                 charge=b["charge"],min_gap_ms=gap,etag=b["etag"],last_modified=b["modified"],
                 sha256=token(b["sha256"]))
        if stage=="metadata":
            need(b["status"]==200 and a["size"]==(26916 if not idx else 64000)
                 and a["range"] is None and a["total"] is None and
                 a["etag"]==a["modified"]==b["etag"]==b["modified"]=="","metadata")
        else:
            span=a["range"]
            need(b["status"]==206 and type(a["total"]) is int and type(span) is list and
                 len(span)==2 and all(type(i) is int for i in span) and
                 0<=span[0]<=span[1]<a["total"] and span[0]%256==(span[1]+1)%256==0
                 and a["total"]%256==0 and span[1]-span[0]+1==a["size"]==b["charge"]
                 and re.fullmatch(r'"[^"\s,]+"',b["etag"]) and b["modified"].endswith(" GMT"),
                 "range")
            if stage=="scan":
                o=ORBIT[idx-14]
                need(a["name"]==f"{o}.csv" and a["etag"]==a["modified"]=="","scan_identity")
                versions[o]=(a["url"],a["total"],b["etag"],b["modified"],span)
                row.update(orbit=o,byte_start=span[0],byte_end=span[1])
                row["projected_sha256"]=row.pop("sha256")
            else:
                j=idx-27
                m,r=plan[j],archive[j]
                url,total,etag,modified,bounds=versions[int(m["orbit"])]
                need(all(m[k]==v for k,v in r.items() if k!="sha256") and
                     m["file"]==a["name"] and m["url"]==a["url"]==url and
                     int(m["file_bytes"])==a["total"]==total and
                     m["etag"]==a["etag"]==b["etag"]==etag and
                     m["last_modified"]==a["modified"]==b["modified"]==modified and
                     span==[int(m["byte_start"]),int(m["byte_end"])] and
                     bounds[0]<=span[0]<=span[1]<=bounds[1] and
                     int(m["nbytes"])==b["charge"] and r["sha256"]==b["sha256"],"packet_binding")
        groups[stage].append(row)
    need({k:csv_digest(rows) for k,rows in groups.items()}==LEDGERS,"receipt_projection")
    need(spent[1]==226048,"budget")


def checked(proof,tables,inventory,journal,manifest):
    need(type(proof) is dict and proof==expected_prereg() and
         type(tables) is dict and tables.keys()==source.HEADERS.keys() and
         type(inventory) is dict, "prereg")
    tables,inventory=tables.copy(),inventory.copy()
    pins=source.HORIZONTAL|source.CUSTODY
    rows={n:parsed(tables[n],h,pins[n]) for n,h in source.HEADERS.items()}
    archive=rows["archive.csv"]
    windows,spans,occupied=source.archive_rows(archive,inventory)
    pts,ids=source.point_rows(rows["spots.csv"],rows["matches.csv"],spans,occupied)
    edges=source.edge_rows(rows["edges.csv"],pts,ids,spans)
    plan=parsed(manifest,PLAN_FIELDS,PLAN)
    check_ledger(journal,plan,archive)
    # One raw-asset claim identity even if a later study has a different name.
    material=pins["archive.csv"]
    receipt=dict(registration=expected_prereg(),packet_set_sha256=material,
                 journal_sha256=digest(journal),inventory_sha256=fingerprint(inventory),
                 packet_count=len(windows),byte_count=sum(inventory.values()),point_count=len(pts))
    return source._Roster(windows,pts,edges,source.CUSTODY_COMMIT), material, fingerprint(receipt)
