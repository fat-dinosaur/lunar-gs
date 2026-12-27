"""Only public PDS labels and the optical catalogue, never image or kernel bodies."""
from datetime import datetime, timezone
import hashlib
import re
import time
import xml.etree.ElementTree as ET

from screen import CAT, PDS, check, digest

NAIF = "https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/"
INDEX = NAIF+"index/checksum.tab"
INDEX_SHA = "2a3a776f920d10226c5a9038823d54345a8af72088ef0c256c44739f94e56d8f"
LROC = "https://pds.lroc.im-ldi.com/data/"
EDR = "LRO-L-LROC-2-EDR-V1.0/"
CDR = "LRO-L-LROC-3-CDR-V1.0/"


def paths(row, level):
    check(level in ("C","E") and row["URL"].startswith(LROC+EDR),"LROC EDR link")
    suffix = row["URL"].removeprefix(LROC+EDR)
    check(re.fullmatch(r"LROLRC_0\d{3}/DATA/(SCI|ESM3)/\d{7}/NAC/M\d+[LR]E\.IMG",suffix)
          and suffix.endswith("/"+row["IMAGE_NAME"]+"E.IMG"),"archive path")
    if level=="C":
        suffix = suffix.replace("LROLRC_0","LROLRC_1").replace("E.IMG","C.IMG")
    src = LROC+(CDR if level=="C" else EDR)+suffix
    url = PDS+("lro-l-lroc-3-cdr/" if level=="C" else "lro-l-lroc-2-edr/")+suffix
    return src,url,url[:-3]+"xml"


def product(row, level, raw):
    name = row["IMAGE_NAME"]+level
    original,img,xml = paths(row,level)
    p = ET.fromstring(raw)
    def field(key):
        s = p.findtext(".//{*}"+key)
        check(s is not None and s.strip(),key)
        return s.strip()
    def fields(key):
        return [e.text.strip() for e in p.findall(".//{*}"+key)]
    source = fields("alternate_id")
    check(source[0]==field("file_name")==name+".IMG" and len(source)==2
          and re.fullmatch("nac"+name[-2].lower()+"[0-9a-f]+",source[1]),name)
    check(field("product_type")==level+"DR" and field("version_id")=="2.0"
          and field("product_version_id")==("v1.9" if level=="C" else row["VERSION_ID"])
          and row["VERSION_ID"]=="v1.8" and field("logical_identifier").endswith("."+name.lower()),"version")
    check(row["QUALITY_ID"]==field("data_quality_id")=="0"
          and field("frame_id")=={"L":"LEFT","R":"RIGHT"}[name[-2]]
          and int(field("orbit_number"))==int(row["ORBIT_NUM"])
          and field("crosstrack_summing")=="1","identity")
    check(fields("axis_name")==["Line","Sample"] and
          fields("elements")==[row["LINES"],row["SAMPLES"]]==["52224","5064"],"shape")
    size = 2 if level=="C" else 1
    check(field("processing_level")==("Calibrated" if size==2 else "Partially Processed")
          and field("data_type")==("SignedLSB2" if size==2 else "UnsignedByte")
          and field("Header/{*}object_length")==field("Array_2D_Image/{*}offset")=="5064"
          and int(field("file_size"))==5064*(1+size*52224),"storage")
    start,stop = fields("start_date_time")[0],fields("stop_date_time")[0]
    first,last = map(datetime.fromisoformat,(start,stop))
    line = field("line_exposure_duration")
    check(p.find(".//{*}line_exposure_duration").get("unit")=="ms"
          and abs(float(line)*.001-float(row["EXP_TIME"]))<=5.001e-7
          and first==datetime.fromisoformat(row["START_TIME"]) and first<last,"timing")
    check("/"+first.strftime("%Y%j")+"/NAC/" in img,"time folder")
    return dict(pid=name,source_id=source[1],lidvid=field("logical_identifier")+"::"+field("version_id"),
                product_version=field("product_version_id"),processing=field("processing_level"),
                orbit=field("orbit_number"),start_utc=start,stop_utc=stop,
                clock_pre=field("spacecraft_clock_preroll_count"),clock_start=field("spacecraft_clock_start_count"),
                clock_stop=field("spacecraft_clock_stop_count"),line_ms=line,
                duration_minus_lines_ms=f"{(last-first).total_seconds()*1000-52224*float(line):.6f}",
                lines=row["LINES"],samples=row["SAMPLES"],quality=field("data_quality_id"),
                data_type=field("data_type"),file_bytes=field("file_size"),img_md5_from_label=field("md5_checksum"),
                xml_bytes=str(len(raw)),xml_sha256=digest(raw),xml=xml,original=original,img=img)


def verify_pairs(products,rows):
    check(len(products)==16 and len(rows)==8,"eight exposures")
    for row,e,c in zip(rows,products[::2],products[1::2],strict=True):
        for key in ("source_id","start_utc","stop_utc","clock_pre","clock_start","clock_stop",
                    "line_ms","orbit","lines","samples","quality"):
            check(c[key]==e[key],"EDR/CDR mismatch "+key)
        for obs,letter in ((e,"E"),(c,"C")):
            check(obs["pid"]==row["IMAGE_NAME"]+letter and
                  (obs["original"],obs["img"],obs["xml"])==paths(row,letter)
                  and obs["orbit"]==row["ORBIT_NUM"]
                  and datetime.fromisoformat(obs["start_utc"])==datetime.fromisoformat(row["START_TIME"]),
                  "incorrect exposure")
    for key in ("source_id","orbit","clock_start"):
        check(len({z[key] for z in products})==8,"collision "+key)
    check(len({z["pid"][:-2] for z in products})==8,"two cameras from one exposure")


def kernel_labels(index,products):
    check(digest(index)==INDEX_SHA,"NAIF inventory version changed")
    choice = {}
    dates = {datetime.fromisoformat(p["start_utc"]).strftime("%Y%j") for p in products}
    for line in index.decode("ascii").splitlines():
        m = re.search(r"/(lrorg|lrolc|lrosc)_(\d{7})_(\d{7})_v(\d+)\.lbl\s*$",line)
        if m:
            for d in dates:
                if m[2]<=d<=m[3]:
                    k = d,m[1]
                    choice[k] = max((int(m[4]),*line.split()),choice.get(k,(0,)))
    check(len(choice)==12 and len(dates)==4,"kernel inventory")
    for (d,kind),(_,md5,path) in sorted(choice.items()):
        yield d,kind,md5,path


def kernel_row(date,kind,md5,path,data):
    check(hashlib.md5(data).hexdigest()==md5,"label checksum "+path)
    def field(key):
        return re.search(r"(?m)^"+key+r"\s*=\s*([^\r\n]+)",data.decode("ascii"))[1].strip('" ')
    kid = field("PRODUCT_ID")
    check(kid==path.split("/")[-1][:-4]+(".bsp" if kind=="lrorg" else ".bc"),"kernel name")
    return dict(date=date,kind=kind,kernel=kid,start_utc=field("START_TIME"),stop_utc=field("STOP_TIME"),
                label_bytes=str(len(data)),label_md5=md5,label_sha256=digest(data),label_url=NAIF+path)


def check_coverage(kernels,products):
    check(len(kernels)==12,"12 label intervals")
    for p in products[::2]:
        start,stop = map(datetime.fromisoformat,(p["start_utc"],p["stop_utc"]))
        tags = [k for k in kernels if k["date"]==start.strftime("%Y%j")]
        check({k["kind"] for k in tags}=={"lrorg","lrolc","lrosc"},"three label classes")
        for k in tags:
            a,b = (datetime.fromisoformat(k[x]).replace(tzinfo=timezone.utc) for x in ("start_utc","stop_utc"))
            check(a<=start<stop<=b,"label time range")


def public_metadata(url):
    # No redirects and no IMG or binary kernel requests. At most 30 calls in a complete run.
    cap = 0
    if url==CAT:
        cap = 4_000_000
    elif url==INDEX:
        cap = 800_000
    elif url.startswith(PDS) and url.endswith(".xml"):
        cap = 40_000
    elif url.startswith(NAIF+"data/") and url.endswith(".lbl"):
        cap = 25_000
    check(cap>0,"metadata only")
    import requests
    time.sleep(1.6)
    with requests.get(url,stream=True,allow_redirects=False,headers={"Accept-Encoding":"identity"},
                      timeout=(10,25)) as r:
        check(r.status_code==200 and int(r.headers.get("Content-Length","0"))<=cap
              and r.headers.get("Content-Encoding","identity")=="identity","HTTP "+str(r.status_code)+" "+url)
        data = r.raw.read(cap+1,decode_content=False)
        check(len(data)<=cap,"size exceeded")
        return data
