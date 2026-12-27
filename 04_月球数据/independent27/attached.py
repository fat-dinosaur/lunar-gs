"""Optional public PDS3 header check, at most 2048 + 3016 bytes per object."""
from datetime import datetime
import re
import time

from screen import check, digest
from evidence import paths, verify_pairs


def part(session,url,size,start,stop):
    check((start,stop) in ((0,2047),(2048,5063)),"header window only")
    length = stop-start+1
    time.sleep(1.6)
    headers = {"Range":f"bytes={start}-{stop}","Accept-Encoding":"identity"}
    with session.get(url,headers=headers,stream=True,allow_redirects=False,timeout=(10,25)) as res:
        h = res.headers
        check(res.status_code==206 and h.get("Content-Range")==f"bytes {start}-{stop}/{size}"
              and h.get("Content-Length")==str(length) and h.get("Content-Encoding","identity")=="identity"
              and "Transfer-Encoding" not in h,"refuse nonexact range "+str(res.status_code))
        b = res.raw.read(length,decode_content=False)
        check(len(b)==length,"short label")
        return b


def fields(b):
    return {k:v.strip().strip('"') for k,v in re.findall(
        r"(?m)^[ \t]*([A-Z0-9_:^]+)[ \t]*=[ \t]*([^\r\n]+)",b.decode("ascii"))}


def prefix(p,first):
    check(len(first)==2048,"prefix")
    d = fields(first)
    for k,v in {"PDS_VERSION_ID":"PDS3","RECORD_TYPE":"FIXED_LENGTH","RECORD_BYTES":"5064",
                "LABEL_RECORDS":"1","^IMAGE":"2","PRODUCT_ID":p["pid"],"ORIGINAL_PRODUCT_ID":p["source_id"],
                "ORBIT_NUMBER":p["orbit"]}.items():
        check(d[k]==v,k)
    check(int(d["FILE_RECORDS"])*5064==int(p["file_bytes"]),"PDS3 size")


def attached(p,first,last):
    prefix(p,first)
    b = first+last
    check(len(b)==5064 and b.rstrip().endswith(b"\nEND"),"unterminated label")
    d = fields(b)
    c = p["pid"].endswith("C")
    for k,v in {"PRODUCT_VERSION_ID":p["product_version"],"PRODUCT_TYPE":"CDR" if c else "EDR",
                "DATA_SET_ID":"LRO-L-LROC-3-CDR-V1.0" if c else "LRO-L-LROC-2-EDR-V1.0",
                "LRO:SPACECRAFT_CLOCK_PREROLL_COUNT":p["clock_pre"],
                "SPACECRAFT_CLOCK_START_COUNT":p["clock_start"],"SPACECRAFT_CLOCK_STOP_COUNT":p["clock_stop"],
                "FRAME_ID":"RIGHT" if p["pid"][-2]=="R" else "LEFT","DATA_QUALITY_ID":"0",
                "CROSSTRACK_SUMMING":"1","LINES":p["lines"],"LINE_SAMPLES":p["samples"],
                "SAMPLE_BITS":"16" if c else "8","UNIT":"Scaled I/F" if c else "RAW_INSTRUMENT_COUNT"}.items():
        check(d[k]==v,k)
    for key in ("start","stop"):
        check(datetime.fromisoformat(d[key.upper()+"_TIME"]+"Z")==datetime.fromisoformat(p[key+"_utc"]),key)
    line,unit = d["LINE_EXPOSURE_DURATION"].split()
    check(unit=="<ms>" and abs(float(line)-float(p["line_ms"]))<5.001e-7,"exposure")
    return dict(pid=p["pid"],prefix_status="206",suffix_status="206",file_bytes=p["file_bytes"],
                header_bytes=str(len(b)),header_sha256=digest(b),record_bytes=d["RECORD_BYTES"],
                label_records=d["LABEL_RECORDS"],image_record=d["^IMAGE"],line_ms=line,
                exposure_code=d["LRO:LINE_EXPOSURE_CODE"],bits=d["SAMPLE_BITS"],unit=d["UNIT"])


def read_headers(rows,products):
    import requests
    verify_pairs(products,rows)
    out = []
    with requests.Session() as s:
        for i,p in enumerate(products):
            url = paths(rows[i//2],"C" if i%2 else "E")[1]
            first = part(s,url,p["file_bytes"],0,2047)
            prefix(p,first)
            last = part(s,url,p["file_bytes"],2048,5063)
            out.append(attached(p,first,last))
    return out
