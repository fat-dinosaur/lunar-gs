"""Optional online provenance audit. No image or science body URL can be requested."""
import argparse
import csv
import json
from pathlib import Path
import re
import time
from geometry import ORBITS, HERE, need, write

PREFIX = "https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/"


def project(buf,o,pid):
    # Detached text label only, select geometry and identifier fields.
    def field(k):
        return re.search(rb"(?m)^"+k+rb"\s*=\s*([^\r\n]+)",buf)[1].strip().strip(b'"').decode("ascii")
    need(field(b"FILE_NAME")==pid+".DAT" and int(field(b"ORBIT_NUMBER"))==o,"identity")
    frame = field(b"COORDINATE_SYSTEM_NAME")
    need(frame=="MEAN EARTH/POLAR AXIS OF DE421","frame changed")
    block = re.search(rb"SPICE_FILE_NAME\s*=\s*\{([^}]+)\}",buf)[1]
    names = [b.decode("ascii") for b in re.findall(rb'"([^"]+)"',block)]
    spk, = [n for n in names if n.lower().startswith("lro") and n.lower().endswith(".bsp")]
    ck = [n for n in names if n.lower().endswith(".bc")]
    need(ck and "de421.bsp" in names,"incomplete source")
    return dict(orbit=o,product=pid,version=field(b"PRODUCT_VERSION_ID"),frame=frame,
                lro_spk=spk,ck="|".join(ck),planet_spk="de421.bsp")


def provenance(previous,online):
    with (previous/"checks.csv").open(encoding="ascii") as f:
        entries = {int(t["orbit"]):t for t in csv.DictReader(f)}
    rows = []
    for o in ORBITS:
        pid = entries[o]["product"]
        url = entries[o]["url"][:-4]+".lbl"
        need(re.fullmatch(re.escape(PREFIX)+r"lro_[a-z0-9_]+/lolardr_\d+\.lbl",url)
             and Path(url).stem.upper()==pid,"detached label only")
        local = previous/"raw"/(pid+".lbl")
        projection = HERE/"raw"/(pid+".json")
        if local.is_file():
            data = project(local.read_bytes(),o,pid)
        elif projection.is_file():
            data = json.loads(projection.read_text("ascii"))
        else:
            import requests
            need(online,"offline: label projection not present")
            time.sleep(1.5)
            with requests.get(url,timeout=(10,30),stream=True,allow_redirects=False,
                              headers={"Accept-Encoding":"identity"}) as response:
                need(response.status_code==200,"label status")
                text = response.raw.read(16001)
                need(len(text)<=16000 and text.startswith(b"PDS_VERSION_ID"),"label size or type")
                data = project(text,o,pid)
            projection.parent.mkdir(exist_ok=True)
            with projection.open("x",encoding="ascii") as f:
                json.dump(data,f)
            print(o,len(text))
        need(data["orbit"]==o and data["product"]==pid,"source ID")
        rows.append(dict(**data,url=url))
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--create",action="store_true")
    a = p.parse_args()
    write("kernels.csv",provenance(a.previous,a.fetch),a.create)
