"""E020 official label checks. The only command here requests the pinned FMT text."""
from fractions import Fraction
import re
import sys

from identity import P, C, digest, need, nomination, freeze, js
from ledger import Job, Book


def fields(text):
    return {k:v.strip().strip('"\'').strip() for k,v in re.findall(
        r"(?m)^[ \t]*([\^A-Z0-9_:]+)[ \t]*=[ \t]*([^\r\n]+)",text)}


def schema(raw):
    P.pin(P.FORMAT,raw)
    sections = re.split(r"END_OBJECT\s*=\s*COLUMN",raw.decode("ascii"))
    need(len(sections)==67,"PDS column count")
    cols = {c["NAME"]:c for c in map(fields,sections[:-1])}
    signed,unsigned = "LSB_INTEGER","LSB_UNSIGNED_INTEGER"
    allowed = [("MET_SECONDS",1,4,signed,None,"-1"),
               ("SUBSECONDS",5,4,unsigned,None,None),
               ("OFFNADIR_ANGLE",241,2,unsigned,"RADIANS * 20,000","65535")]
    for i in range(1,6):
        for axis,offset in (("LONGITUDE",1),("LATITUDE",5)):
            allowed.append((f"{axis}_{i}",40*i+offset,4,signed,"DEGREES * (10**7)","-2147483648"))
        allowed.append((f"SHOT_FLAG_{i}",40*i+37,4,unsigned,None,None))
    for name,pos,size,typ,unit,missing in allowed:
        col = cols[name]
        need(col["DATA_TYPE"]==typ and int(col["BYTES"])==size and int(col["START_BYTE"])==pos
             and col.get("UNIT")==unit and col.get("MISSING_CONSTANT")==missing,"FMT "+name)
    return {name:pos for name,pos,*_ in allowed}


def fmt(book):
    url = P.FORMAT
    raw,receipt = book.take(Job("metadata","lolardr.fmt",url,P.PINS[url][0]))
    summary = dict(url=url,bytes=len(raw),sha256=digest(raw),http=receipt["status"],
                   one_based_fields=schema(raw),rdr_body_bytes=0)
    return raw,{"format.json":js(summary)}


def validate_label(data,p,track):
    n = P.label(data,p)
    a = fields(data.decode("ascii"))
    start,end = (int(a["SPACECRAFT_CLOCK_"+k+"_COUNT"]) for k in ("START","STOP"))
    need(all(start<=q.met<=end and p.start<=q.utc<=p.stop for qs in track.values() for q in qs),
         "clock out of bounds")
    need(a["SOFTWARE_VERSION_ID"]=="5.0" and a["PRODUCT_RELEASE_DATE"]=="2014-09-15"
         and p.stop<P.utc(a["PRODUCT_CREATION_TIME"])<P.utc(a["PRODUCT_RELEASE_DATE"]), "release")
    spice = re.search(r"SPICE_FILE_NAME\s*=\s*\{([^}]+)\}",data.decode("ascii"))[1]
    names = re.findall(r'"([^"]+)"',spice)
    spk, = [x for x in names if x.startswith("LRO_") and x.endswith(".bsp")]
    ck = [x for x in names if x.endswith(".bc")]
    need("de421.bsp" in names and ck,"frame provenance")
    return dict(orbit=p.orbit,product=p.name,label_url=p.url("lbl"),label_bytes=len(data),
                label_sha256=digest(data),version=a["PRODUCT_VERSION_ID"],software=a["SOFTWARE_VERSION_ID"],
                created_utc=a["PRODUCT_CREATION_TIME"],released=a["PRODUCT_RELEASE_DATE"],
                spk=spk,ck="|".join(ck),product_start=a["START_TIME"],product_stop=a["STOP_TIME"],
                met_start=start,met_stop=end,product_records=n,file_bytes=n*256)


def scan_line(row,fs,span):
    start,end = span.byte_range
    anchor = fs[min(fs)][0].utc-P.utc(row["product_start"])
    a = Fraction(anchor.days*86400+anchor.seconds)+Fraction(anchor.microseconds,10**6)
    duration = Fraction(max(fs)-min(fs),C.HZ)
    need(a>=0 and span.first==(28*a)//1-639 and span.last==(28*(a+duration))//1+140
         and row["product_records"]==span.rows and row["product"]==span.product,"fixed span")
    return dict(**row,windows=len({p[0].site for p in fs.values()}),frames=len(fs),
                spots=sum(map(len,fs.values())),scan_first_record=span.first,scan_last_record=span.last,
                scan_records=span.count,byte_start=start,byte_end=end,scan_bytes=end-start+1)


if __name__ == "__main__":
    need(sys.argv[1:] in ([],["--format"]),"mode")
    freeze(nomination()[2])
    acquire = bool(sys.argv[1:])
    with Book("metadata" if acquire else None) as book:
        raw,summary = fmt(book)
        freeze(summary,acquire)
