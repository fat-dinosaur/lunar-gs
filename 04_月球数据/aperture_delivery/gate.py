"""E022 paired qualification projections. No geometry generation, sample drawing or scoring."""
import json
import math

from .source import digest,need
from .preflight import token,pairs,fingerprint

# e2068af draft corrected before drawing: text-only erratum to the latitude counts.
PROTOCOL="578bdefd6b7732964625d3591d4a75f8e5abb4fc"
ENGINE="05_算法代码/aperture_pair/"
OLD="05_算法代码/eimmart_pair/"
ENGINE_COMMIT="c216e5e41940837fb7549b0b8e5faa14ff5c593b"
FROZEN={
    ENGINE+"__init__.py":"e132903b7a7e9ad85487149158ed9dbe90f101ffb5f5a8d553998e029836977b",
    ENGINE+"bindings.py":"8efb98a169c8eb8b130fa81c211758934ef1ad51299c344f22ff673af26f7b92",
    ENGINE+"solver.py":"da7867459f9ddf594d6c0f5685434606eae6e6413a12631198792c98b0052ade",
    ENGINE+"target.py":"ea4b6c08c79c8e2145b7bf98ef0abbaf4f6c56c5e9332eb4188c93ef83263787",
    ENGINE+"diagnostics.py":"91897f149408e28b2a96c3e9e50cd01808807f4e1cadf856ec9daafadaa45864",
    ENGINE+"sources.json":"c2ac3601301a0a209f4bbd182034391fc11743517d5cfbe917ea599d2c291c6b",
    ENGINE+"camera_sources.json":"5f06f30cf15c960654f9b99f3cba66ebee4a9c43550451a16a7010d2090ae837",
    "06_实验与结果/protocols/E022.json":"7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f",
    "06_实验与结果/protocols/E022_实施.md":"be870437643c41954b51ac1eb5872b3d640e4de508fa405e5667d24a55d07feb",
    "05_算法代码/eimmart_pair/sources.json":"3f0757ee00390ad720545811c8eeba5b536215969759683f93d4ac6dabbd5b4b",
    "05_算法代码/eimmart_pair/camera_sources.json":"5f06f30cf15c960654f9b99f3cba66ebee4a9c43550451a16a7010d2090ae837",
    "05_算法代码/eimmart_pair/target.py":"8d094bc95849157ea70807e01624c5b5ed786b578d64021799265ebcf658ee93",
}
POOL={1863,3081,4124,4992,7773,8296}
ARM={"input_sha256","chosen","status","error_m","error_px","common6","common","support6","support10"}
CASE={"group","band","window","old","new","gain6","loss6","gain10","loss10"}


def source_lock(files):
    """Consume only public text bytes supplied by the caller. Never import either engine."""
    need(type(files) is dict and files and all(
        type(k) is str and k.split("/")[0] in {"04_月球数据","05_算法代码","06_实验与结果"}
        and not set(k.split("/")) & {"",".","..","local"} and "\\" not in k
        and k.endswith((".py",".json",".md")) and type(b) is bytes and 0<len(b)<8_000_000
        and b"\r" not in b for k,b in files.items()),"source_files")
    hashes={k:digest(v) for k,v in files.items()}
    need(all(hashes.get(k)==v for k,v in FROZEN.items())
         and all(ENGINE+n in files for n in ("sources.json","target.py")),"engine_or_protocol")
    required=set(FROZEN)
    old_manifests={OLD+"sources.json",OLD+"camera_sources.json"}
    for name in (*sorted(old_manifests),ENGINE+"sources.json",ENGINE+"camera_sources.json"):
        doc=json.loads(files[name].decode("utf8"),object_pairs_hook=pairs)
        need(type(doc) is dict,"source_schema")
        keys=["sha256_lf"]
        if name==ENGINE+"sources.json":
            keys.append("upstream_sha256_lf")
        for key in keys:
            pins=doc.get(key)
            need(type(pins) is dict and pins and all(hashes.get(k)==token(v) for k,v in pins.items()),
                 "unbound_"+key)
            if key=="upstream_sha256_lf":
                need(pins.keys()==old_manifests,"upstream_list")
            required.update(pins)
    need(required==hashes.keys(),"source_set")
    return fingerprint(hashes)


def integer(n,maximum=16641):
    need(type(n) is int and 0<=n<=maximum,"grid_count")
    return n


def real(x):
    return type(x) in (int,float) and math.isfinite(x)


def arm(x):
    need(type(x) is dict and x.keys()==ARM,"arm_schema")
    token(x["input_sha256"])
    need(type(x["status"]) is str and x["status"] and
         integer(x["common"])<=integer(x["common6"]) and
         all(type(x[k]) is bool for k in ("support6","support10"))
         and (not x["support10"] or x["support6"]),"arm")
    chosen=x["chosen"]
    dz,db=x["error_m"],x["error_px"]
    need(type(chosen) is dict and all(real(chosen.get(k)) for k in ("height_m","bias_px","score"))
         and real(dz) and real(db),"original_chosen")
    need(abs(dz)<=40 and abs(db)<=4,"dangerous_peak")
    need(x["status"]=="ok" or (not x["common6"] and not x["support6"]),"rejected_maps")
    need(not x["support6"] or x["common6"]>0,"empty_six")
    need(not x["support10"] or x["common"]>0,"empty_ten")
    ok=x["status"]=="ok" and abs(dz)<=20 and abs(db)<=1
    six=ok and x["common6"]>=13313 and x["support6"]
    return six,six and x["common"]>=13313 and x["support10"]


def paired(cases,windows):
    """Rows in a then b order. Bands 1..5 are south-to-north latitude bins."""
    need(type(cases) is list and len(cases)==10,"pair_count")
    seen,images=set(),set()
    counts=[[0,0],[0,0]]
    better=[0,0]
    worse=[0,0]
    for group in (0,1):
        tracks,bands=set(),set()
        for row in cases[5*group:5*group+5]:
            need(type(row) is dict and row.keys()==CASE and row["group"]=="ab"[group]
                 and type(row["band"]) is int and 1<=row["band"]<=5,"group")
            w=row["window"]
            need(type(w) is str and w in windows and w not in seen,"window_reuse")
            orbit=int(w.split("-")[0])
            need(orbit in POOL and orbit not in tracks,"orbit_pool")
            seen.add(w)
            tracks.add(orbit)
            bands.add(row["band"])
            a,b=row["old"],row["new"]
            arm(a)
            qualified=arm(b)
            need(a["input_sha256"] not in images,"image_reuse")
            images.add(a["input_sha256"])
            for field in ("input_sha256","status","chosen","error_m","error_px"):
                need(fingerprint(a[field])==fingerprint(b[field]),"pair_"+field)
            for k,(col,suffix) in enumerate((("common6","6"),("common","10"))):
                x,y=a[col],b[col]
                gain,loss=integer(row["gain"+suffix]),integer(row["loss"+suffix])
                need(gain<=y and loss<=x and x-loss==y-gain and x+gain<=16641,"mask_account")
                counts[k][group]+=int(qualified[k])
                better[k]+=int(y>x)
                worse[k]+=int(y<x)
            # common is a subset of common6 in each arm, so both the
            # intersection and the union of the two arms inherit inclusion.
            need(a["common"]-row["loss10"]<=a["common6"]-row["loss6"]
                 and a["common"]+row["gain10"]<=a["common6"]+row["gain6"],"nested_masks")
        need(len(bands)==5,"band_coverage")

    def passes(k):
        return min(counts[k])>=4 and sum(counts[k])>=9 and better[k]>=9 and worse[k]==0

    need(passes(0),"six_gate")
    return dict(six=counts[0],ten=counts[1],strict_increases=better,decreases=worse,
                six_passed=True,ten_passed=passes(1),paired_sha256=fingerprint(cases))
