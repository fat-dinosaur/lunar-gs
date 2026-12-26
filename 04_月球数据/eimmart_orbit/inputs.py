"""Build or verify the E020 offline manifest, with a separate transfer record."""
import argparse
import csv
import json
from contract import CACHE, HERE, PIDS, PLAN, check, definitions, digest, locked, table
from acquire import NAIF, HEADS, REGULAR, GRAIL, tx, common, cost, header, kern, kernel_url
from platform_ck import assemble


def inventory():
    _, cams = locked()
    check(not (CACHE/"serial.lock").exists() and (CACHE/"checksum.tab").exists(), "session incomplete")
    hashes = tx.archive(None)
    rows = []
    def add(solution, kind, name, url, known=None):
        path = CACHE/name
        sha = digest(path)
        check(path.resolve()==path and (known is None or sha==known), name)
        md5 = ""
        if url.startswith(NAIF):
            md5 = hashes[url.removeprefix(NAIF)]
            kern.checksum(path,md5)
        rows.append(dict(solution=solution,kind=kind,file=name,bytes=path.stat().st_size,
                         sha256=sha,archive_md5=md5,url=url))
    parsed = definitions("right","parsed",CACHE=CACHE,PIDS=PIDS,PLAN=PLAN).parsed
    for pid,ref in zip(PIDS,cams,strict=True):
        tx.xml_geometry(pid)
        tx.validate_head((CACHE/(pid+".lbl")).read_bytes()[:2048],pid)
        m = parsed(pid)
        check(m["PRODUCT_ID"]==ref["pid"] and m["START_TIME"]==ref["start"] and m["STOP_TIME"]==ref["stop"]
              and m["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"]==ref["sclk"]
              and float(m["LINE_EXPOSURE_DURATION"].split()[0])==float(ref["label_ms"])
              and abs(float(parsed(pid,"xml")["LINE_EXPOSURE_DURATION"].split()[0])*1e-3
                      -float(ref["exposure_s"]))<1e-12, "inconsistent metadata")
        add("both","label",pid+".xml",ref["cdr"][:-4]+".xml")
        add("both","label",pid+".lbl",ref["cdr"])
    for r in common():
        add("both",r["kind"],r["file"],r["url"],r["sha256"])
    for sol,name in (("grail",GRAIL),("regular",REGULAR),*HEADS.items()):
        n,buf = header(None,name,hashes)
        with (CACHE/name).open("rb") as f:
            check(f.read(1024)==buf and (CACHE/name).stat().st_size==n, name)
        add(sol,"ck" if name in HEADS.values() else "spk",name,kernel_url(name))
    meta = {}
    for v in ("v02","v01"):
        meta[v] = assemble(None,hashes,v)
        add(v,"ck","e020_"+v+".bc","local:two_complete_CK3_arrays/"+v)
    return {"inputs.csv":table(rows),"segments.json":json.dumps(meta,indent=2)+"\n"}


def journal():
    records = tx.charges()
    req,resp = records[::2],records[1::2]
    check(len(req)==len(resp)>0 and all(a["time"]<=b["end"] for a,b in zip(req,resp)), "journal")
    delay = min(r["time"]-prev["end"] for r,prev in zip(req[1:],resp[:-1]))
    check(delay>=1.5 and cost()<1_000_000_000, "transport")
    slices = {(0,2048),(2048,3016)}
    imgs = [r for r in req if r["url"].endswith(".IMG")]
    check(all(r["url"].split("/")[-1][:-4] in PIDS and (r["start"],r["limit"]) in slices
              for r in imgs), "IMG scope")
    return dict(requests=len(req),reserved_bytes=cost(),min_gap_s=round(delay,4),
                measured_success_bytes=sum(r.get("read",0) for r in resp),
                failed_attempts=sum("read" not in r for r in resp),attached_label_calls=len(imgs),
                sha256_naif_index=digest(CACHE/"checksum.tab"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    for name,body in inventory().items():
        if args.create:
            with (HERE/name).open("x",encoding="utf8",newline="\n") as f:
                f.write(body)
        else:
            check((HERE/name).read_text("utf8")==body,"different "+name)
    audit = journal()
    if args.create:
        with (HERE/"transfer.json").open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(audit,indent=2)+"\n")
    else:
        check(json.loads((HERE/"transfer.json").read_text("utf8"))==audit, "original ledger mismatch")
    print(audit)
