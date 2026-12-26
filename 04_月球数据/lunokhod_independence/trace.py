"""Offline E008 provenance audit. No image, terrain, RDR packet or numeric SPICE array reads."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
PAIR = ["M1113965174RC","M1113986482RC"]
ORBITS = [1028,1723,2593,5200,6243,7460,8155,8850]
SPK = "lro_es_04_grgm900c_l600.bsp"
ALT = "lrorg_2012350_2013074_v01.bsp"
HEAD = "lrolc_2012366_2013032_v09.bc"
BUS = "lrosc_2013021_2013032_v02.bc"
OLD = "lrosc_2013021_2013032_v01.bc"
PCK = "moon_pa_de421_1900_2050.bpc"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name,rows,create):
    w = io.StringIO()
    writer = csv.DictWriter(w,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if create:
        with (HERE/name).open("x",encoding="utf8",newline="\n") as f:
            f.write(w.getvalue())
    else:
        require((HERE/name).read_text("utf8")==w.getvalue(),name)
    print(name,len(rows),hashlib.sha256(w.getvalue().encode()).hexdigest()[:16])


def daf(path):
    """Read DAF file record, comment area and summary descriptors only. Never seek to data addresses."""
    with path.open("rb") as f:
        h = f.read(1024)
        require(h[88:96] in (b"LTL-IEEE",b"BIG-IEEE"),"architecture")
        endian = "<" if h[88:96]==b"LTL-IEEE" else ">"
        nd,ni = struct.unpack_from(endian+"ii",h,8)
        i = struct.unpack_from(endian+"i",h,76)[0]
        require(nd==2 and ni in (5,6) and 2<=i<3000,"header")
        body = b"".join(f.read(1024)[:1000] for _ in range(i-2)).split(b"\x04")[0]
        lines = body.replace(b"\0",b"\n").decode("ascii").splitlines()
        descriptors,seen = [],set()
        while i:
            require(i not in seen,"DAF cycle")
            seen.add(i)
            f.seek((i-1)*1024)
            record = f.read(1024)
            i,_,count = map(int,struct.unpack_from(endian+"ddd",record))
            stride = 8*(nd+(ni+1)//2)
            require(0<count<=(1024-24)//stride,"summary count")
            for j in range(count):
                # Ignore the final pair of integer array addresses.
                descriptors.append(struct.unpack_from(endian+"dd"+"i"*(ni-2),record,24+j*stride))
    return lines,descriptors


def camera(root,rss,create):
    src = root/"04_月球数据/lunokhod_orbit"
    plan = json.loads((src/"plan.json").read_text("utf8"))
    require(plan["reference_frame"]=="MOON_ME_DE421" and plan["products"]==PAIR
            and plan["primary"]=="grail, pds3, bus v02, instrument v09","camera setup")
    # Only camera geometry configurations, never a prediction or product file.
    modes = json.loads((src/"geometry.json").read_text("utf8"))
    inventory = [r for r in table(src/"inputs.csv") if r["kind"]!="label"]
    check = {
        SPK:{51:"crossovers constructed with LOLA",52:"were also used",139:"GRGM900C",141:"600"},
        ALT:{3874:"S-band Doppler and range",3960:"S-band Doppler and range"},
        BUS:{53:"2013027_2013028_v03",972:"telemetry",981:"MTASS"},
        OLD:{53:"2013027_2013028_v01"},
        HEAD:{70:"2013027_2013028_v07",3426:"temperature",3448:"loess",3449:"25,000 NAC pairs"},
        PCK:{46:"moon_pa_de421_1900-2050.bpc"},
        "moon_080317.tf":{548:"MOON_ME_DE421",578:"31007",585:"MOON_PA_DE421"},
        "moon_assoc_me.tf":{305:"MOON_ME"},
        "lro_lroc_v20.ti":{360:"GLD100",364:"ground control points",557:"INS-85610_FOCAL_LENGTH"},
        "lro_frames_2014049_v01.tf":{409:"-85000",731:"-85610"}
    }
    evidence,descs = [],{}
    for r in inventory:
        name = r["file"]
        require(Path(name).name==name and r["pool"] in ("orbit","local","lalt_orbit"),"pool")
        path = root/"local"/("lunokhod_orbit" if r["pool"]=="local" else r["pool"])/name
        require(path.stat().st_size==int(r["bytes"]),name)
        proofs = check.get(name,{})
        if proofs:
            if path.suffix in (".bc",".bpc",".bsp"):
                lines,d = daf(path)
                descs[name] = d
            else:
                lines = path.read_text("latin1").splitlines()
            for i,term in proofs.items():
                require(term in lines[i-1],f"{name} line {i}")
        evidence.append(dict(solution=r["solution"],kind=r["kind"],file=name,
                             checked_lines="|".join(map(str,proofs)),manifest_sha256=r["sha256"],url=r["url"]))
    require(all(len([r for r in inventory if r["solution"] in ("both",mode,bus)])==13
                for mode,bus in [("grail","v02"),("regular","v02"),("grail","v01")]),"kernel count")
    for name,ids in [(BUS,(-85000,1,3,1)),(OLD,(-85000,1,3,1)),(HEAD,(-85610,-85000,3,1))]:
        require({d[2:] for d in descs[name] if d[2]==ids[0]}=={ids},"CK metadata")
    for name in (ALT,SPK):
        require({d[2:] for d in descs[name]}=={(-85,301,1,13)},"SPK frame")
    rows = []
    for mode,ephem,platform in [("grail_v02",SPK,BUS),("regular_v02",ALT,BUS),("grail_v01",SPK,OLD)]:
        for pid in PAIR:
            c = modes[mode]["cameras"][pid]
            t,u = c["first_last_et_s"]
            utc0,utc1 = c["first_last_utc"]
            label = rss[Path(SPK).stem.upper()]
            require(label["start"]<utc0<utc1<label["stop"],"SPK epoch")
            require({key:v["file"] for key,v in c["intervals"].items()}==
                    {"-85":ephem,"-85000":platform,"-85610":HEAD},"coverage metadata")
            segments = [j for j,d in enumerate(descs[ephem],1) if d[0]<=t<=u<=d[1]]
            require(len(segments)==1,"SPK summary interval")
            rows.append(dict(mode=mode,pid=pid,utc0=utc0,utc1=utc1,spk=ephem,segment_1=segments[0],
                             body=-85,center=301,ref=1,spk_type=13,bus_ck=platform,right_ck=HEAD,
                             output=plan["reference_frame"]))
    save("cameras.csv",rows,create)
    save("evidence.csv",evidence,create)


def lola(folder,rss,create):
    # Labels are identified by the preceding pinned manifest and checked before any text selection.
    previous = HERE.parent
    kernel = {int(r["orbit"]):r for r in table(previous/"lunokhod_sites/kernels.csv")}
    products = table(previous/"lunokhod_rdr/products.csv")
    require([int(p["orbit"]) for p in products]==ORBITS,"orbits")
    rows = []
    for p in products:
        o = int(p["orbit"])
        k = kernel[o]
        file = p["label"]
        require(re.fullmatch(r"lolardr_\d+\.lbl",file),"label only")
        raw = (folder/file).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==p["label_sha256"],"label digest")
        lines = raw.decode("ascii").splitlines()
        spice = re.search(r"SPICE_FILE_NAME\s*=\s*\{([^}]+)\}",raw.decode("ascii"))[1]
        names = re.findall(r'"([^"]+)"',spice)
        for f in (k["lro_spk"],*k["ck"].split("|"),"de421.bsp","moon_assoc_me.tf","moon_080317.tf",
                  "moon_pa_de421_1900-2050.bpc","naif0010.tls","lro_frames.tf"):
            require(f in names,"RDR kernels")
        clk, = [f for f in names if f.endswith(".tsc")]
        require("GRVFLD.LLGM-1" in lines[16] and "MEAN EARTH/POLAR AXIS OF DE421" in lines[29],
                "RDR frame")
        candidate = k["lro_spk"].removesuffix(".bsp").replace("_201311_","_")
        label = rss[candidate]
        require(label["start"]<p["start_utc"]<p["stop_utc"]<label["stop"]
                and label["created"].startswith("2013-11"),"phase mismatch")
        rows.append(dict(orbit=o,rdr=p["product"],rdr_label=k["url"],spk_in_rdr=k["lro_spk"],
                         ck=k["ck"],sclk=clk,rss_phase=candidate,phase_dates_cover_rdr=True,
                         binary_identity_proven=False))
    save("rdr.csv",rows,create)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project",type=Path)
    parser.add_argument("labels",type=Path)
    parser.add_argument("--create",action="store_true")
    args=parser.parse_args()
    labels = {v["product"]:v for v in table(HERE/"rss.csv")}
    require(len(labels)==9,"label set")
    camera(args.project,labels,args.create)
    lola(args.labels,labels,args.create)
