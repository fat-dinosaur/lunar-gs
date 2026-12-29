"""Pinned array joins for disclosed T11. One station in memory at a time."""
from argparse import ArgumentParser
import csv
from hashlib import sha256, file_digest
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[1]/"records"
MARKS = HERE.parent/"R278"
SHAPE = (1216,1936)
LIGHTS = ("30","270")
TOPS = tuple(range(80,1100,192))


def check(ok,*args):
    if not ok:
        raise ValueError(args)


def parser():
    p = ArgumentParser()
    for key in ("polar","double","e49","e51"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--create",action="store_true",help="only create missing summary tables")
    return p


def load_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def tabulate(rows):
    f = io.StringIO()
    fields = list(rows[0])
    w = csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
    w.writeheader()
    for row in rows:
        check(list(row)==fields,"columns")
        w.writerow({k:format(v,".11g") if isinstance(v,(float,np.floating)) else v
                    for k,v in row.items()})
    return f.getvalue()


def verify(tables,create):
    for name,rows in tables.items():
        data = tabulate(rows)
        path = HERE/name
        if create and not path.exists():
            with path.open("x",encoding="utf-8",newline="") as f:
                f.write(data)
        check(path.read_text(encoding="utf-8")==data,"summary changed",name)
        print(name,len(rows),sha256(data.encode()).hexdigest()[:16])


def meta(e,name="predictions"):
    return json.loads((RECORDS/f"E0{e}"/(name+".json")).read_bytes())


def signed(path,digest):
    with path.open("rb") as f:
        check(file_digest(f,"sha256").hexdigest()==digest,"signature",path.name)
    return np.load(path,allow_pickle=False)


def grid(a,dtype):
    check(a.shape==SHAPE and a.dtype==dtype,"grid",a.shape,a.dtype)
    return a


def layers(d,z,dr,zr):
    ok = np.isfinite(d)
    check(np.array_equal(ok,np.isfinite(z)) and np.all(d[ok]>0) and np.all(z[ok]>0),"invalid pair")
    return np.where(~ok,0,np.where(np.abs(z-zr)>1,3,np.where(np.abs(d-dr)<=1,1,2))).astype("u1")


def marks(s,idx):
    sig = json.loads((MARKS/"signatures.json").read_bytes())
    for file in ("reader1.json","reader2.json","terrain278.py"):
        h = sha256((MARKS/file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        check(h==sig["files"][file],file)
    sys.path.insert(0,str(MARKS))
    import terrain278
    labels = terrain278.labels(s)
    check([sha256(a.tobytes()).hexdigest() for a in labels]==sig["stations"][s]["labels"],"R278")
    masks = terrain278.combine(*labels)
    selected = [masks[k].ravel()[idx] for k in ("lower","band","other","unresolved")]
    check(np.all(sum(x.astype("i1") for x in selected)==1),"terrain cells")
    return np.select(selected,[1,2,3,4]).astype("u1")


def pc7(arg,p,d,vl,idx,q,fb,hash49,hash51):
    """Rebuild E051 row-major central mask from E042, verify against all 96 E049 rows."""
    result = np.full(idx.size,np.nan)
    code = np.full(idx.size,255,"u1")
    zcheck = np.full(idx.size,np.nan)
    for y in TOPS:
        tag = f"{p}_sgbm_{y}"
        win = slice(y,y+96)
        dm = d[win]
        supported = np.isfinite(dm)&vl[win]
        central = supported.copy()
        central[:16] = False
        central[80:] = False
        # Addresses in Q are sorted. Rows 16:80 here are global rows y+16:y+80.
        rc = np.flatnonzero(central)
        use = q[win].ravel()[rc]
        addresses = rc[use]+y*SHAPE[1]
        take = np.searchsorted(idx,addresses)
        check(np.array_equal(idx[take],addresses) and np.isnan(result[take]).all(),tag)
        with signed(arg.e49/"run"/tag/"init.npz",hash49[tag]["files"]["init.npz"]) as a:
            check(np.array_equal(a["mask"],supported) and
                  np.array_equal(a["start"],dm[supported]),"start",tag)
            raw = a["raw"][(central&q[win])[supported]].astype(float)
        pred = hash51[tag]
        with signed(arg.e51/"run"/tag/"PC.npz",pred["files"]["PC.npz"]) as a:
            x,c = a["d"],a["code"]
            check(x.shape==c.shape==(rc.size,)==(pred["n"],),tag)
            step = x-dm.ravel()[rc]
            check(np.all(np.abs(step)<.800000001) and np.all((c%4==0)|(step==0)),tag)
            result[take],code[take] = x[use],c[use]
            zcheck[take] = np.where(step[use]==0,raw,fb/x[use])
    return result,code,zcheck


def station(arg,s):
    check(s in ("A","B","C"),s)
    r = meta(42,"scores")[s]
    with signed(arg.polar/"eval"/(s+".npz"),r["reference_sha256"]) as a:
        q = grid(a["q"],np.bool_)
        idx = np.flatnonzero(q)
        check(idx.size==r["q"],s)
        z = grid(a["depth_m"],np.float64).ravel()[idx]
        dr = grid(a["disparity_px"],np.float64).ravel()[idx]
    y,x = np.divmod(idx,SHAPE[1])
    band = ((y-96)%192<64)&(y>=96)&(y<1120)
    reg = marks(s,idx)
    ds,zs = [],[]
    refs = meta(46)["stations"][s]["predictions"]
    for m in ("H","J","F"):
        with signed(arg.double/"predictions"/f"{s}_{m}.npz",refs[m]["sha256"]) as a:
            ds.append(grid(a["disparity_px"],np.float32).ravel()[idx])
            zs.append(grid(a["depth_m"],np.float32).ravel()[idx])
    j = np.isfinite(ds[1])
    for v in (ds,zs):
        check(np.array_equal(v[0],np.where(j,v[1],v[2]),equal_nan=True),s,"H branch")
    h,hd = zs[0].astype(float),ds[0].astype(float)
    del ds,zs
    pin,orth,cal = meta(42),meta(49)["blocks"],meta(51)["records"]
    fb = pin["baseline_m"]*pin["K"][0][0]
    check(np.all(z>0) and np.allclose(z*dr,fb,rtol=1e-9),"reference units")
    lamps = []
    for light in LIGHTS:
        p = s+"_"+light
        sig = pin["views"][p]
        file = p+".npz"
        with signed(arg.polar/"run/inputs"/file,sig["input_sha256"]) as a:
            left,right = [grid(a[key],np.uint16) for key in ("left","right")]
            vl,vr = [grid(a["valid_"+key],np.bool_) for key in ("left","right")]
            check(max(left.max(),right.max())<=4095 and np.all(grid(a["roi"],np.bool_)[q]),p)
            check(float(a["K"][0,0])*a["baseline_m"]==fb and np.all(vl[q]),p,"camera")
        with signed(arg.polar/"run/predictions"/file,sig["prediction_sha256"]) as a:
            d = grid(a["disparity_px"],np.float32)
            d0 = d.ravel()[idx].astype(float)
            z0 = grid(a["depth_m"],np.float32).ravel()[idx].astype(float)
        layer = layers(d0,z0,dr,z)
        ok = layer>0
        check(np.allclose(d0[ok]*z0[ok],fb,rtol=3e-7) and np.all(np.isfinite(h[ok]+hd[ok])),p,"support")
        pc,code,zcheck = pc7(arg,p,d,vl,idx,q,fb,orth,cal)
        check(np.array_equal(np.isfinite(pc),band&ok),p,"bands")
        lamps.append(SimpleNamespace(pair=p,d=d0,z=z0,layer=layer,pc=pc,code=code,zpc=zcheck,
                                     left=left,right=right,vl=vl,vr=vr))
    check(np.array_equal(np.isfinite(h),np.isfinite(hd)) and
          np.allclose((h*hd)[np.isfinite(h)],fb,rtol=3e-7),s,"H units")
    return SimpleNamespace(s=s,idx=idx,x=x,y=y,z=z,dr=dr,reg=reg,band=band,
                           hz=h,hd=hd,j=j,lamps=lamps)
