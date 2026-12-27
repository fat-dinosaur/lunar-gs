"""Fixed-slice reader and reconstruction of E036 frozen inputs. No network access."""
from functools import lru_cache
import json
import math
from pathlib import Path

from support import (CACHE, FAMILY, NEW, OLD, PIDS, PUB, ROOT, SLICES, boxes, check, height_sets,
                     np, panel, position, project, sha256, stem, ticks, trials)

LIMITS = ((12696,19179),(12814,19164))
SCALE = 3.05185094759972e-5
KEYS = [m+s for m in "FTGP" for s in "ab"]


def verify_files():
    stamps={}
    for exp in (32,34,36,38):
        base=PUB/f"records/E0{exp}"
        src=(base/"manifest.json").read_bytes()
        tab=json.loads(src)
        prefix=f"06_实验与结果/replication/E0{exp}/"+("windows/" if exp==32 else "panels/")
        selected={ROOT/name:h for name,h in tab["inputs"].items() if name.startswith(prefix)}
        check(len(selected)==(15 if exp==32 else 30),"panel count",exp)
        if exp!=32:
            selected[base/"trials.csv"]=tab["outputs"]["trials.csv"]
        if exp==38:
            selected[base/"summary.json"]=tab["outputs"]["summary.json"]
        for file,h in selected.items():
            check(sha256(file.read_bytes()).hexdigest()==h,"published digest",file.name)
        stamps[exp]=sha256(src).hexdigest()
    return stamps


def rectangle(i,k):
    """Unbuffered per-row seeks; no bytes outside the public rectangle."""
    rec=boxes(k)[i]
    y,end,x,stop=rec["bounds"]
    lo,hi=LIMITS[i]
    check(lo<=y<end<=hi and 26<=x<stop<=5018,"restricted columns/lines")
    root=Path.cwd()/"local/observations/E032"/PIDS[i]
    nr,nc=end-y,stop-x
    buf=bytearray(nr*nc*2)
    for stride in (512,701):
        for first in range(lo,hi,stride):
            last=min(first+stride,hi)
            start,finish=max(first,y),min(last,end)
            if start>=finish:
                continue
            file=root/f"lines-{first}-{last}.bin"
            check(file.resolve()==file and file.stat().st_size==(last-first)*10128,"partition")
            with file.open("rb",buffering=0) as f:
                for j in range(start,finish):
                    f.seek((j-first)*10128+x*2)
                    row=memoryview(buf)[(j-y)*2*nc:(j-y+1)*2*nc]
                    if stride==512:
                        check(f.readinto(row)==2*nc,"row length")
                    else:
                        check(row==f.read(2*nc),"partition difference")
    check(sha256(buf).hexdigest()==rec["sha256"],"E032 bytes",k,i)
    codes=np.frombuffer(buf,dtype="<i2").reshape(nr,nc)
    check((codes>=-32752).all() and rec["size"]==rec["valid"]==codes.size, "invalid mask")
    return codes


def lookup(codes,box,x,y):
    """Factorized bilinear interpolation on valid integer codes before I/F scaling."""
    r,c=np.floor(y).astype(int)-box[0],np.floor(x).astype(int)-box[2]
    dx,dy=x-np.floor(x),y-np.floor(y)
    b,d=r+(dy>0),c+(dx>0)
    return SCALE*((1-dx)*((1-dy)*codes[r,c]+dy*codes[b,c])+
                  dx*((1-dy)*codes[r,d]+dy*codes[b,d]))


def history(k,w):
    out=[]
    with np.load(CACHE/(stem(k,w)+".npz"),allow_pickle=False) as f:
        r=json.loads(f["receipt"].item())
        check((r["k"],r["w"])==(k,w),"job")
        for i,pid in enumerate(PIDS):
            a=f[pid]
            check([sha256(x).hexdigest() for x in a]==r["cameras"][i]["hashes"],"cache stamp")
            y,b,x,d=boxes(k)[i]["bounds"]
            m=np.unpackbits(a,axis=1,count=(b-y)*(d-x),bitorder="little").view(bool)
            out.append(m.reshape(3,b-y,d-x))
    return r,out


@lru_cache(None)
def frozen():
    tab=[r for r in trials(36) if r["method"]=="I"]
    index={(int(r["k"]),int(r["width_m"]),r["model"]):r for r in tab}
    check(len(index)==len(tab)==120,"E036 rows")
    return index


def surfaces(k,w,tau):
    """Select only from the archived per-profile training peaks; never rescore other peaks."""
    old,new={},{}
    old_doc=panel(36,k,w)
    grid,h0=height_sets(k)
    check(len(old_doc["profiles"])==225,"profiles")
    for name in KEYS:
        m,side=name
        col=side+"_"
        r=frozen()[k,w,m]
        p=[t["peak"][0][1+(side=="b")] for t in old_doc["profiles"]]
        ok=[i for i,(kind,*_) in enumerate(FAMILY) if (i==0 or (m!="F" and kind in ("T",m))) and p[i]]
        check(ok and int(r["tau"])==tau and r[col+"index"]!="NA","winner unavailable",k,w,name)
        j=min(ok,key=lambda i:(-p[i][2],i))
        h=float(r[col+"label"])
        kind,a,b,d=FAMILY[j]
        check(int(r[col+"index"])==j and float(p[j][0])==h and h*8 in h0 and
              r[col+"kind"]==kind and (a,b,d)==tuple(int(r[col+x]) for x in "xyd")
              and abs(p[j][2]-float(r[col+"score"]))<=1e-9,"winner identity")
        old[name]=h+ticks(kind,a,b,d,OLD)/8.
        new[name]=h+ticks(kind,a,b,d,NEW)/8.
        if d:
            x,y=NEW.T
            radius=x**2+y**2
            f=np.exp(-2*radius) if kind=="G" else np.maximum(0,1-radius)**2
            avg=math.fsum(f)/len(f)
            for suffix,z in [("0",avg),("-",2*avg-f)]:
                new[name+suffix]=h+np.rint(8*(a*x+b*y+d*z))/8.
    check(all(x.min()*8>=grid[0] and x.max()*8<=grid[-1] for x in new.values()),"dense bounds")
    return old,new


def sample(cam,codes,k,w,i,tau,xy,fields):
    box=boxes(k)[i]["bounds"]
    e,n=position(k,w,tau if i else 0,xy)
    x,y=project(cam,e,n,np.array(list(fields.values())),box)
    return x,y,lookup(codes,box,x,y)


def original(k,w,tau,cams,raw,old,masks):
    signals=[]
    winners=[]
    for i,cam in enumerate(cams):
        u,v,z=sample(cam,raw[i],k,w,i,tau,OLD,old)
        signals.append(z)
        y,_,x,_=boxes(k)[i]["bounds"]
        hit=np.zeros_like(masks[i][0])
        for ix in (np.floor(u).astype(int)-x,np.ceil(u).astype(int)-x):
            for iy in (np.floor(v).astype(int)-y,np.ceil(v).astype(int)-y):
                hit[iy,ix]=True
                check(masks[i][2,iy,ix].all(),"winner not reachable")
                for s,sl in enumerate(SLICES):
                    check(masks[i][s,iy[:,sl],ix[:,sl]].all(),"old phase")
        winners.append(hit)
    delta=[]
    witness={}
    for m in "FTGP":
        rec=frozen()[k,w,m]
        high=True
        for name in (m+"a",m+"b"):
            a,b=(x[KEYS.index(name)] for x in signals)
            for sl,side in zip(SLICES,"ab"):
                u,v=a[sl]-a[sl].mean(),b[sl]-b[sl].mean()
                p,q=np.linalg.norm(u),np.linalg.norm(v)
                use=min(p,q)>=.003*math.sqrt(u.size)
                tag=name[1]+("_score" if side==name[1] else "_transfer")
                check(use==(rec[tag]!="NA"),"old texture",name,side)
                if use:
                    rho=u@v/(p*q)
                    delta.append(abs(rho-float(rec[tag])))
                    high &= bool(rho>=.96)
                else:
                    high=False
        witness[m]=int(high and np.max(abs(old[m+"a"]-old[m+"b"]))<=4)
        check(witness[m]==int(rec["witness"]),"old joint",k,w,m)
    check(max(delta)<1.e-9,"old score",max(delta))
    return winners,witness,len(delta),float(max(delta))
