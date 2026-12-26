"""Generated in memory. No fixtures, Git reads, actual rosters, files, or packet directories."""
from collections import Counter
from datetime import datetime,timedelta
from hashlib import sha256
from itertools import combinations
import struct

from . import source as reg

OFFSETS=(48,88,128,168,208)


def csv_data(name,rows):
    return (reg.HEADERS[name]+"\n"+"".join(",".join(map(str,row))+"\n" for row in rows)).encode()


def fixture():
    windows,points,mappings,required,extra,same=[],[],[],[],[],[]
    total=0
    blocks,values={},[]
    for orbit in reg.ORBIT:
        seq=1_000_000
        idx=0
        for _ in range(28):
            n=3 if len(windows)<155 else 2
            name=f"{orbit}-{seq}-{n}"
            packet=bytearray([0xa5])*(n*256)
            first=201+idx
            by_frame=[]
            for j in range(n):
                off=256*j
                delta,tick=divmod(idx*150_000_000,2**32)
                met=555000+orbit+delta
                utc=(datetime(1901,1,1)+timedelta(milliseconds=35*idx)).isoformat()
                angle=idx%500
                struct.pack_into("<iI",packet,off,met,tick)
                struct.pack_into("<H",packet,off+240,angle)
                ids=[]
                for slot in ((1,2,3,4,5) if total<536 else (2,5)):
                    k=off+OFFSETS[slot-1]
                    lon=-50_000_000+slot
                    lat=-120_000_000+idx
                    flag=0x100
                    val=1_700_000_000+(len(points)*137)%997-500
                    struct.pack_into("<ii",packet,k-8,lon,lat)
                    struct.pack_into("<I",packet,k+28,flag)
                    packet[k:k+4]=val.to_bytes(4,"little",signed=True)
                    key=f"{orbit}/{seq+j}/{slot}"
                    ck=f"{orbit}/{met}/{tick}/{slot}"
                    ids.append(key)
                    points.append((name,key,ck,utc,f"{(lon+3600000000)/1e7:.7f}",f"{lat/1e7:.7f}"))
                    mappings.append((f"{orbit}/{first+j}/{slot}",name,key,ck,orbit,first+j,slot,j,flag,angle))
                    values.append(val)
                pairs=list(combinations(ids,2))
                if total<59:
                    pairs.pop()
                same.extend(("same",name,a,b,orbit) for a,b in pairs)
                by_frame.append(ids)
                idx+=1
                total+=1
            cross=[("cross",name,a,b,orbit) for x,y in combinations(by_frame,2) for a in x for b in y]
            required.append(cross[0])
            extra.extend(cross[1:])
            blocks[name]=bytes(packet)
            last=first+n-1
            windows.append((name,name+".bin",orbit,f"LOLARDR_{orbit:09d}",first,last,
                            256*(first-1),256*last-1,n*256,sha256(packet).hexdigest()))
            seq+=n
    edges=same+required+extra[:8179-len(required)]
    counts=Counter((k,o) for k,_,a,b,o in edges)
    detail=[(k,w,a,b,"25","15",1,13*counts[k,o]) for k,w,a,b,o in edges]
    tables={name:csv_data(name,rows) for name,rows in [
        ("archive.csv",windows),("spots.csv",points),("matches.csv",mappings),("edges.csv",detail)]}
    return tables,blocks,values


# All identities below are invented; no input paths are resolved.
def artificial_ledger(tables):
    import csv
    from io import StringIO
    archive=list(csv.DictReader(StringIO(tables["archive.csv"].decode())))
    events=[]
    rows={stage:[] for stage in ("metadata","scan","packets")}
    plans=[]
    etag,mod='"artificial:0"',"Wed, 03 Jan 1900 23:00:00 GMT"

    def emit(stage,name,url,size,total=None,start=None,cap=None,sha=None,orbit=None):
        i=1+len(events)//2
        when=i*2_000_000_000
        a=dict(phase="begin",attempt=i,stage=stage,name=name,url=url,size=cap or size,
               range=None if start is None else [start,start+size-1],total=total,
               etag=etag if stage=="packets" else "",modified=mod if stage=="packets" else "",
               reserve=(cap or size)+1,start_ns=when)
        b=dict(phase="end",attempt=i,status=200 if stage=="metadata" else 206,charge=size,
               sha256=sha or sha256(name.encode()).hexdigest(),etag=etag if total else "",
               modified=mod if total else "",end_ns=when+1_000_000)
        events.extend((a,b))
        row=[i,name,url,b["status"],size,1999 if i>1 else "",b["etag"],b["modified"]]
        if stage=="scan":
            row.extend([orbit,start,start+size-1])
        rows[stage].append(row+[b["sha256"]])

    def url(o):
        return f"https://example.invalid/fixture/lolardr_{o:09d}.dat"

    emit("metadata","lolardr.fmt","https://example.invalid/test.fmt",26916)
    for o in reg.ORBIT:
        emit("metadata",f"lolardr_{o:09d}.lbl",url(o)[:-4]+".lbl",5000,cap=64000)
    for o in reg.ORBIT:
        emit("scan",f"{o}.csv",url(o),1200*256,3000*256,256,orbit=o)
    for r in archive:
        o=int(r["orbit"])
        plans.append([r[k] for k in ("window","orbit","product","first_record","last_record",
                                     "byte_start","byte_end","nbytes","file")]+[3000*256,url(o),etag,mod])
        emit("packets",r["file"],url(o),int(r["nbytes"]),3000*256,int(r["byte_start"]),sha=r["sha256"])
    def dump(header,data):
        f=StringIO()
        csv.writer(f,lineterminator="\n").writerows([header.split(","),*data])
        return f.getvalue().encode()
    manifest=dump("window,orbit,product,first_record,last_record,byte_start,byte_end,nbytes,"
                  "file,file_bytes,url,etag,last_modified",plans)
    header="attempt,name,url,status,charge,min_gap_ms,etag,last_modified,"
    summary={}
    for stage in rows:
        tail="orbit,byte_start,byte_end,projected_sha256" if stage=="scan" else "sha256"
        summary[stage]=sha256(dump(header+tail,rows[stage])).hexdigest()
    return manifest,events,summary


def fake_files():
    import json
    old="05_算法代码/eimmart_pair/"
    new="05_算法代码/aperture_pair/"
    shared="05_算法代码/pretend/solver.py"
    files={"06_实验与结果/protocols/E022.json":b"{}\n","06_实验与结果/protocols/E022_实施.md":b"sample\n",
           old+"target.py":b"old\n",new+"target.py":b"new\n",shared:b"shared source\n"}
    one={shared:sha256(files[shared]).hexdigest()}
    for name in ["sources.json","camera_sources.json"]:
        files[old+name]=json.dumps({"sha256_lf":one,"name":name}).encode()
    for part in ("__init__.py","bindings.py","solver.py","diagnostics.py"):
        files[new+part]=(part+" example\n").encode()
    files[new+"camera_sources.json"]=files[old+"camera_sources.json"]
    files[new+"sources.json"]=json.dumps({"sha256_lf":one,"upstream_sha256_lf":{
        old+k:sha256(files[old+k]).hexdigest() for k in ("sources.json","camera_sources.json")}}).encode()
    return files


def registration(blocks):
    cases=[]
    for batch,group in enumerate("ab"):
        for band,o in enumerate((1863,3081,4124,4992,7773),1):
            w=[n for n in blocks if n.startswith(f"{o}-")][batch]
            old=dict(status="ok",input_sha256=sha256(w.encode()).hexdigest(),
                     chosen=dict(height_m=2.,bias_px=0.,score=.78,peak=3),error_m=20.,error_px=1.,
                     common6=13312,common=13311,support6=True,support10=True)
            new=old|dict(common6=13314,common=13313)
            cases.append(dict(group=group,band=band,window=w,old=old,new=new,
                              gain6=3,loss6=1,gain10=2,loss10=0))
    return dict(trial="E022",engine="aperture_pair",scope="ten",freeze_sha256="1"*64,
                gate_sha256="2"*64,prediction_sha256="3"*64,review_contract_sha256="4"*64,cases=cases)
