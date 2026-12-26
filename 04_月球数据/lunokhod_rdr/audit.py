"""Blind audit of geometry, identity, length and integrity. No import of the scorer."""
import argparse
from datetime import datetime
import json
import csv
import struct
from acquire import filename
from freeze import CACHE, HERE, ORBITS, contract, dump, e7, need, sha
from labels import verify


def selected_geometry(block,base,spot):
    """Exactly four 32-bit fields in the agreed order. No quality or radius accesses."""
    need(type(spot) is int and 1<=spot<=5 and type(base) is int and base>=0 and base%256==0
         and len(block)%256==0 and base+256<=len(block),"invalid block geometry")
    met,tick = struct.unpack_from("<iI",block,base)
    lon,lat = struct.unpack_from("<ii",block,base+40*spot)
    return met,tick,lon,lat


def compare(block,w,p):
    o,r,s = [int(p[k]) for k in ("orbit","record","spot")]
    need(p["key"]==f"{o}/{r}/{s}" and p["key"] in w["point_keys"].split("|") and o==w["orbit"] and
         p["site"]==w["site"] and w["first_record"]<=r<=w["last_record"],"unknown key")
    base = (r-w["first_record"])*256
    need(len(block)==w["nbytes"] and base+w["byte_start"]==(r-1)*256,"record alignment")
    values = selected_geometry(block,base,s)
    need(values==(int(p["met"]),int(p["tick"]),e7(p["lon_e_deg"]),e7(p["lat_n_deg"])),
         "clock or coordinate mismatch: "+p["key"])
    return base


def receipt_index():
    receipts = {}
    entries = [json.loads(line) for line in (CACHE/"requests.jsonl").read_text("utf8").splitlines()]
    for item in entries:
        if "payload_sha256" not in item:
            continue
        spans = item["ranges"] or [None]
        need(len(spans)==len(item["payload_sha256"]),"receipt count")
        for span,digest in zip(spans,item["payload_sha256"]):
            need(item["status"]==(206 if span else 200),"status")
            receipts[item["url"],tuple(span or ()),digest] = item
    return entries,receipts


def transfer(entries,windows,labels,fmt):
    allowed = {fmt["url"]:set()}
    for label in labels.values():
        allowed[label["url"]] = set()
    for w in windows:
        url = labels[w["orbit"]]["url"][:-4]+".dat"
        allowed.setdefault(url,set()).add((w["byte_start"],w["byte_end"]))
    for item in entries:
        spans = {tuple(span) for span in item["ranges"]}
        need(item["url"] in allowed and spans<=allowed[item["url"]]
             and bool(spans)==bool(allowed[item["url"]]),"request outside contract")
    intervals = [y["start"]-x["end"] for x,y in zip(entries,entries[1:])]
    info = dict(requests=len(entries),metadata_requests=sum(s["status"]==200 for s in entries),
                accepted_range_requests=sum(s["status"]==206 and "payload_sha256" in s for s in entries),
                discarded=sum("payload_sha256" not in s for s in entries),
                charged_response_bytes=sum(s["charge"] for s in entries),
                min_gap_s=round(min(intervals),3))
    need(min(intervals)>=1.3 and info["charged_response_bytes"]<400_000_000,"pacing or budget")
    return info


def audit(create=False):
    windows,points,kernels = contract()
    fmt,labels = verify(windows,points,kernels)
    entries,receipts = receipt_index()
    transport = transfer(entries,windows,labels,fmt)
    pinned = {}
    if not create:
        with (HERE/"archive.csv").open(encoding="ascii") as f:
            pinned = {e["file"]:e["sha256"] for e in csv.DictReader(f)}
        need(len(pinned)==len(windows),"pinned ledger")
    need((fmt["url"],(),fmt["sha256"]) in receipts,"format receipt")
    ledger,index,products = [],[],[]
    seen,clocks = set(),set()
    for o in ORBITS:
        label = labels[o]
        need((label["url"],(),label["label_sha256"]) in receipts,"label receipt")
        url = label["url"][:-4]+".dat"
        npts = nframes = nwindows = 0
        etags = set()
        previous = None
        max_delta = 0.
        for w in windows:
            if w["orbit"]!=o:
                continue
            name = filename(w)
            path = CACHE/name
            need(not path.is_symlink() and path.stat().st_size==w["nbytes"],"length")
            blob = path.read_bytes()
            digest = sha(blob)
            need(create or pinned.get(name)==digest,"frozen SHA mismatch")
            receipt = receipts[url,(w["byte_start"],w["byte_end"]),digest]
            etags.add(receipt["etag"])
            ledger.append(dict(site=w["site"],orbit=o,product=w["product"],file=name,url=url,
                               first_record=w["first_record"],last_record=w["last_record"],
                               first_byte=w["byte_start"],last_byte=w["byte_end"],bytes=len(blob),
                               sha256=digest,etag=receipt["etag"],last_modified=receipt["modified"]))
            nwindows += 1
            per_frame = {}
            for key in w["point_keys"].split("|"):
                need(key not in seen,"duplicate")
                p = points[key]
                base = compare(blob,w,p)
                r,s = int(p["record"]),int(p["spot"])
                met,tick = int(p["met"]),int(p["tick"])
                info = (met,tick,p["utc"])
                need(info==per_frame.setdefault(r,info),"split clock")
                npts += 1
                seen.add(key)
                index.append(dict(key=key,site=w["site"],file=name,record_in_file_0=base//256,
                                  met_offset_0=base,lon_offset_0=base+40*s,lat_offset_0=base+40*s+4))
            for r,(met,tick,stamp) in sorted(per_frame.items()):
                nframes += 1
                need((o,met,tick) not in clocks,"duplicate firing")
                clocks.add((o,met,tick))
                utc = datetime.fromisoformat(stamp)
                if previous:
                    dr = r-previous[0]
                    dt = met-previous[1]+(tick-previous[2])/2**32
                    du = (utc-previous[3]).total_seconds()
                    need(min(dr,dt,du)>0,"time order")
                    max_delta = max(max_delta,abs(du-dt))
                previous = (r,met,tick,utc)
        need(len(etags)==1,"object version changed")
        products.append(dict(**label,windows=nwindows,selected_records=nframes,selected_spots=npts,
                             selected_bytes=nframes*256,max_clock_increment_gap_us=round(max_delta*1e6,4)))
    need(seen==points.keys() and len(clocks)==612,"incomplete audit")
    result = dict(trial="E008",protocol_commit="b7d64bf",source_commit="2a6b8a7",
                  schema=fmt,geometry=dict(status="exact",sites=len(ledger),records=len(clocks),keys=len(index),
                  clock_mismatches=0,longitude_e7_mismatches=0,latitude_e7_mismatches=0,
                  utc_reconstructed=False),transfer=transport,metadata_bytes=fmt["bytes"]+
                  sum(v["label_bytes"] for v in products),record_bytes=sum(w["bytes"] for w in ledger),
                  real_score_fields_read=False,predictions_sealed_here=False)
    for file,table in [("products.csv",products),("archive.csv",ledger),("key_index.csv",index)]:
        result[file+"_sha256_lf"] = dump(HERE/file,table,create)
    if not create:
        # Timing and retries are provenance of the initial acquisition, not invariants of a refetch.
        recorded = json.loads((HERE/"audit.json").read_text("utf8"))["transfer"]
        if recorded!=transport:
            print("new transfer statistics, compare immutable metadata and packet digests only")
            result["transfer"] = recorded
    dump(HERE/"audit.json",result,create)
    print(result["geometry"])
    print(transport)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    audit(p.parse_args().create)
