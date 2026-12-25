"""Validate PDS3 label text, independent of any science packet."""
from datetime import datetime
import re
from freeze import CACHE, FMT, sha, need, ORBITS


def fields(text):
    return {k:v.strip().strip("\"'").strip() for k,v in
            re.findall(r"(?m)^[ \t]*([\^A-Z0-9_:]+)[ \t]*=[ \t]*([^\r\n]+)",text)}


def schema(raw):
    sections = re.split(r"END_OBJECT\s*=\s*COLUMN",raw.decode("ascii"))
    need(len(sections)==67,"column count")
    cols = {}
    for section in sections[:-1]:
        values = fields(section)
        cols[values["NAME"]] = values
    targets = [("MET_SECONDS",1,"LSB_INTEGER",None,"-1"),
               ("SUBSECONDS",5,"LSB_UNSIGNED_INTEGER",None,None)]
    for i in range(1,6):
        targets.extend([(f"LONGITUDE_{i}",40*i+1,"LSB_INTEGER","DEGREES * (10**7)","-2147483648"),
                        (f"LATITUDE_{i}",40*i+5,"LSB_INTEGER","DEGREES * (10**7)","-2147483648"),
                        (f"RADIUS_{i}",40*i+9,"LSB_INTEGER","MILLIMETERS","-1")])
    for name,start,dtype,unit,missing in targets:
        col = cols[name]
        need(col["START_BYTE"]==str(start) and col["BYTES"]=="4" and col["DATA_TYPE"]==dtype
             and col.get("UNIT")==unit and col.get("MISSING_CONSTANT")==missing,name)
    return dict(name="lolardr.fmt",url=FMT,bytes=len(raw),sha256=sha(raw),columns=66,
                checked_fields=[t[0] for t in targets])


def verify(windows,points,kernels):
    fmt = schema((CACHE/"lolardr.fmt").read_bytes())
    labels = {}
    for o in ORBITS:
        k = kernels[o]
        product = k["product"]
        file = product.lower()+".lbl"
        raw = (CACHE/file).read_bytes()
        text = raw.decode("ascii")
        a = fields(text)
        expect = {"PDS_VERSION_ID":"PDS3","DATA_SET_ID":"LRO-L-LOLA-3-RDR-V1.0",
                  "INSTRUMENT_ID":"LOLA","TARGET_NAME":"MOON",
                  "PRODUCT_ID":product+"_DAT","FILE_NAME":product+".DAT","^TABLE":product+".DAT",
                  "RECORD_TYPE":"FIXED_LENGTH","PRODUCT_TYPE":"RDR","PRODUCT_VERSION_ID":k["version"],
                  "SOFTWARE_VERSION_ID":"5.0","PRODUCT_RELEASE_DATE":"2014-09-15","RECORD_BYTES":"256",
                  "ROWS":a["FILE_RECORDS"],"ROW_BYTES":"256","COLUMNS":"66","^STRUCTURE":"LOLARDR.FMT",
                  "COORDINATE_SYSTEM_NAME":k["frame"],"ORBIT_NUMBER":str(o)}
        for key,value in expect.items():
            need(a[key]==value,f"{o}: {key}")
        names = re.findall(r'"([^"]+)"',re.search(r"SPICE_FILE_NAME\s*=\s*\{([^}]+)\}",text)[1])
        need(all(t in names for t in [k["planet_spk"],k["lro_spk"],*k["ck"].split("|")]),"SPICE")
        utc0,utc1 = (datetime.fromisoformat(a[key]) for key in ("START_TIME","STOP_TIME"))
        need(utc0<utc1<datetime.fromisoformat(a["PRODUCT_CREATION_TIME"])<
             datetime.fromisoformat(a["PRODUCT_RELEASE_DATE"]),"epoch")
        rows = int(a["ROWS"])
        need(all(v["last_record"]<=rows for v in windows if v["orbit"]==o),"boundary")
        need(all(utc0<=datetime.fromisoformat(p["utc"])<=utc1
                 for p in points.values() if int(p["orbit"])==o),"time bounds")
        labels[o] = dict(orbit=o,product=product,version=a["PRODUCT_VERSION_ID"],
                         software=a["SOFTWARE_VERSION_ID"],created=a["PRODUCT_CREATION_TIME"],
                         released=a["PRODUCT_RELEASE_DATE"],start_utc=a["START_TIME"],stop_utc=a["STOP_TIME"],
                         frame=k["frame"],spk=k["lro_spk"],records=rows,file_bytes=256*rows,
                         label=file,url=k["url"],label_bytes=len(raw),label_sha256=sha(raw))
    return fmt,labels
