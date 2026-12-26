"""Pinned public E020 nomination only. No private data, implicit fetch, or inferred GDS fields."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / "local/eimmart_rdr"
PACKETS = LOCAL / "packets"
JOURNAL = LOCAL / "journal.jsonl"
GEO = "b7c22a4f4682b3cec7603544239b3305ad25b180"
BASE = "cf4679ee862b69a8dd98eac18e387062d89ac6b2"
UP = "04_月球数据/eimmart_region/"
ORBIT = (1168,1863,2038,3081,4124,4992,6730,7601,7773,8296,8468,8991,9686)
COUNTS = dict(windows=364, frames=883, spots=3374, same=5648, cross=8179)
PAIR = ["M1098408548","M1098422839"]
GDS_SHA = "c7a7304c08c8a6412d6c5c34e8a02034f6165dfeb95500c95658ac0328b0e679"
PINS = {"queue.csv":"0a90585625328e2483983bad4994a6a6d176d0ae2ff938abe0eb87b7f7f3ae8e",
        "tracks.csv":"65f3901913bd170304b4e6e21f8a59eb67e842b02d5871cb8f4942262ecaf810"}


def digest(raw):
    return sha256(raw).hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def blob(commit, path):
    need(re.fullmatch("[0-9a-f]{40}",commit), "expected commit id")
    return subprocess.check_output(["git","cat-file","blob",commit+":"+path],cwd=ROOT)


def shared():
    # Only the two algorithm-only modules, never E014 nomination, cache or transport.
    pins = {"custody":"0d7ec7bad127a2e279839adfdca8f36def18f9df9e8fc6523ffcc8cc8fec135e",
            "pds":"5a9b3fa49770b0bf3ae2246de2927c90901727226ad09ea8aedc9ac37f88127d"}
    parent = HERE.parent/"next_rdr"
    for name, token in pins.items():
        need(name not in sys.modules and digest((parent/(name+".py")).read_bytes())==token,
             "foreign or changed common code")
    sys.path.insert(0,str(parent))
    try:
        import custody, pds
        for mod in (custody,pds):
            need(Path(mod.__file__).resolve()==parent/(mod.__name__+".py"), "module collision")
        return custody, pds
    finally:
        sys.path.pop(0)
        for name in pins:
            sys.modules.pop(name,None)


C, P = shared()


def table(data):
    reader = csv.DictReader(StringIO(data.decode("ascii")))
    cols = reader.fieldnames
    need(cols and len(set(cols)) == len(cols), "schema")
    rows = list(reader)
    need(rows and all(None not in r and None not in r.values() for r in rows), "bad CSV")
    return rows


def csv_bytes(rows):
    f = StringIO()
    writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("ascii")


def js(obj):
    return (json.dumps(obj, ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()


def freeze(outputs, create=False):
    for filename, data in outputs.items():
        path = HERE / filename
        need(path.parent == HERE and path.resolve() == path and not path.is_symlink(), "output path")
        if create:
            with path.open("xb") as dest:
                dest.write(data)
        need(path.read_bytes().replace(b"\r\n",b"\n")==data, "changed "+filename)
        print(filename, digest(data), flush=True)


def sources():
    old = {n:blob(BASE,"04_月球数据/next_region/"+n) for n in PINS}
    need(all(digest(old[n]) == pin for n,pin in PINS.items()), "queue changed")
    q, = [r for r in table(old["queue.csv"]) if r["rank"]=="4"]
    need([q[k] for k in ("name","ifpasp","image1","image2")] ==
         ["EIMMARTA","NAC_IFPASP_24118N065624_1",*PAIR], "wrong region")
    previous = [r for r in table(old["tracks.csv"]) if r["rank"]=="4" and r["side"]=="RR"]
    names = ("audit.json","exclusion.json","cameras.csv","tracks.csv","centers.csv","spots.csv","edges.csv")
    src = {k:blob(GEO,UP+k) for k in names}
    tracks = table(src["tracks.csv"])
    need(tracks == previous and len(tracks)==29 and
         tuple(int(r["orbit"]) for r in tracks if r["reason"]=="eligible")==ORBIT, "track set")
    cams = table(src["cameras.csv"])
    need([(x["pid"],x["frame"],int(x["orbit"])) for x in cams]==
         [(PAIR[0]+"RC","RIGHT",14225),(PAIR[1]+"RC","RIGHT",14227)], "not RR")
    doc = json.loads(src["audit.json"])
    sel = doc["selection"]
    need((sel["site"],sel["rank"],sel["side"],sel["N"],sel["orbits"]) ==
         ("EIMMARTA",4,"RR",13,list(ORBIT)) and all(sel[k]==n for k,n in COUNTS.items())
         and doc["sha256"]["points4.xy"]==GDS_SHA, "selection or projection")
    excl = json.loads(src["exclusion.json"])
    need(excl["internal_related_query"]==[7601] and set(ORBIT)<=set(excl["new_orbits"])
         and set(excl["new_observations"])==set(q["exclude_observations"].split("|"))
         and not excl["overlaps_previous_orbits"] and not excl["overlaps_previous_observations"]
         and doc["checked"][0]["related_orbits"]["M152451994"]==7601, "exclusions")
    return src


def parse(spots, centers, edges):
    indexed, owned, clocks, keys, slots = {}, {}, {}, set(), defaultdict(set)
    for w in centers:
        site = w["window"]
        o,s,n = (int(w[k]) for k in ("orbit","first_seq","frames"))
        need(site==f"{o}-{s}-{n}" and o in ORBIT and s>=0 and 1<=n<=3 and site not in indexed,
             "window identity")
        indexed[site] = w
        for j in range(s,s+n):
            need((o,j) not in owned,"duplicate firing")
            owned[o,j] = site
    need(Counter(int(w["orbit"]) for w in centers) == {o:28 for o in ORBIT} and
         len(owned)==883 and len(spots)==3374, "cardinality")
    sites = {}
    for x in spots:
        site,local,key = x["window"],x["local_id"],x["clock_key"]
        o,m,t,i = map(int,key.split("/"))
        oo,seq,ii = map(int,local.split("/"))
        need((o,i)==(oo,ii) and owned.get((o,seq))==site and key==f"{o}/{m}/{t}/{i}" and
             local==f"{o}/{seq}/{i}" and local not in sites and key not in keys and
             1<=i<=5 and 0<=m<2**31 and 0<=t<C.HZ,"point identity")
        lon,lat = C.e7(x["lon_e"]),C.e7(x["lat_n"])
        need(653820000<=lon<=658580000 and 235930000<=lat<=246490000, "outside registered box")
        need(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{1,9}",x["utc"]), "UTC format")
        P.utc(x["utc"])
        stamp = m*C.HZ+t,x["utc"]
        need(clocks.setdefault((o,seq),stamp)==stamp, "split firing")
        slots[o,seq].add(i)
        keys.add(key)
        sites[local] = site, o, seq
    need(owned.keys()==clocks.keys() and min(map(len,slots.values()))>=2,"missing frame/slot")
    bounds = []
    for o in ORBIT:
        seqs = sorted(j for a,j in owned if a==o)
        for s,t in zip(seqs,seqs[1:]):
            (a,x),(b,y) = clocks[o,s],clocks[o,t]
            need(a<b and P.utc(x)<P.utc(y), "clock order")
            if owned[o,s]==owned[o,t]:
                need(t==s+1 and 30*C.HZ <= 1000*(b-a) <= 45*C.HZ, "cadence")
        (t0,utc0),(t1,utc1) = clocks[o,seqs[0]],clocks[o,seqs[-1]]
        low = 780+28*(t1-t0)//C.HZ
        bounds.append(dict(orbit=o,frames=len(seqs),spots=sum(len(slots[o,j]) for j in seqs),
                           first_utc=utc0,last_utc=utc1,first_clock=t0,last_clock=t1,
                           min_scan_bytes=256*low,max_scan_bytes=256*(low+1)))
    seen, amounts, count = set(),defaultdict(Fraction),Counter()
    for row in edges:
        k,w,a,b = (row[x] for x in ("kind","window","a","b"))
        sig = tuple(sorted([a,b]))
        sa,o,ia = sites[a]
        sb,ob,ib = sites[b]
        den = int(row["weight_denominator"])
        need(sa==sb==w and o==ob and a!=b and sig not in seen and den>0 and
             k==("same" if ia==ib else "cross"), "edge identity")
        seen.add(sig)
        amounts[o,k] += Fraction(1,den)
        count[w,k] += 1
    for k in ("same","cross"):
        need(all(amounts[o,k]==Fraction(1,13) for o in ORBIT)
             and all(count[w,k]==int(indexed[w][k]) for w in indexed)
             and sum(count[w,k] for w in indexed)==COUNTS[k],"edge coverage or weights")
    return bounds


def nomination():
    src = sources()
    spots,centers,edges = (table(src[n+".csv"]) for n in ("spots","centers","edges"))
    bounds = parse(spots,centers,edges)
    info = dict(trial="E020",site="EIMMARTA",rank=4,side="RR",source_commit=GEO,orbits=ORBIT,
                blocked_related_orbit=7601,**COUNTS,source_projection_sha256=GDS_SHA,
                clock_sha256_lf=digest("".join(r["clock_key"]+"\n" for r in spots).encode()),
                min_scan_bytes=sum(r["min_scan_bytes"] for r in bounds),
                max_scan_bytes=sum(r["max_scan_bytes"] for r in bounds),packet_bytes=883*256,
                source={k:dict(bytes=len(v),sha256=digest(v)) for k,v in src.items()})
    return spots,centers,{"geometry.json":js(info),"clock_bounds.csv":csv_bytes(bounds)}


def attach(spots,centers,flags):
    need(list(flags[0])==["clock_key","flag","off"] and len(flags)==len(spots), "GDS columns")
    groups = defaultdict(list)
    for x,r in zip(spots,flags,strict=True):
        need(r["clock_key"]==x["clock_key"] and r["flag"]=="0" and
             re.fullmatch(r"\d+(\.\d+)?",r["off"]) and 0<=Fraction(r["off"])<=2, "GDS join or quality")
        o,m,t,i = map(int,x["clock_key"].split("/"))
        seq = int(x["local_id"].split("/")[1])
        groups[x["window"]].append(C.Point(x["window"],o,seq,P.utc(x["utc"]),m,t,i,
                                         C.e7(x["lon_e"]),C.e7(x["lat_n"]),0,float(r["off"])))
    windows = tuple(C.Window(w["window"],int(w["orbit"]),int(w["first_seq"]),int(w["frames"]),
                             tuple(groups.pop(w["window"]))) for w in centers)
    tracks = C.frames(windows)
    need(not groups and tuple(tracks)==ORBIT and sum(map(len,tracks.values()))==883, "partial join")
    return windows


if __name__ == "__main__":
    need(sys.argv[1:] in ([],["--create"]), "mode")
    freeze(nomination()[2], bool(sys.argv[1:]))
