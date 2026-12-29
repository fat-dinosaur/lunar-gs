"""Load R305 only after the full commit seal. Independently match the E059 raw rows."""
import csv
from dataclasses import dataclass
import sys
from predict import (ROOT, REC, RUN, LOCK, HERE, TOPS, WIDTH, ROWS, RANGES, KEYS, np,
                     digest, load, need, verify, read_strip)

EXPECTED = "86820df74350c0aac81e1408acfcf0691653285ccd9c4761957db13ef270b093"
ARCHIVE = ROOT.parent/"dec29-lab/local/e59/run"
E59 = REC/"E059"
AREAS = ("lower","upper","full")


def locked():
    need(digest(LOCK,True)==EXPECTED,"R305 prediction lock")
    seal,info = verify()
    manifest = load(E59/"manifest.json")
    need(not manifest["dirty_inputs"],"E059")
    for path in (REC/"E042/scores.json",E59/"predictions.json",
                 *(HERE.parent/"R278"/f for f in ("reader1.json","reader2.json","terrain278.py"))):
        need(digest(path,True)==manifest["inputs"][path.relative_to(ROOT).as_posix()],path.name)
    need(digest(E59/"trials.csv",True)==manifest["outputs"]["trials.csv"],"E059 scores")
    with (E59/"trials.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = {(x["pair"],x["area"]):x for x in csv.DictReader(f)
                if x["method"]=="raw" and x["pair"] in KEYS}
    need(len(rows)==18,"raw rows")
    return seal,info,rows


@dataclass
class State:
    code: np.ndarray
    err: np.ndarray
    fine: np.ndarray
    gross: np.ndarray
    valid: np.ndarray
    edge: np.ndarray


def classify(code,fb,dt,zt,lo):
    # Same native float32 conversion as E042, including for changed disparity.
    valid = code>0
    z = fb/np.where(valid,code/np.float32(16),np.float32(1.))
    need(z.dtype==np.float32,"E042 precision")
    err = np.where(valid,abs(z.astype(float)-zt),0.)
    gross = valid & (err>1.)
    fine = valid & ~gross & (abs(code.astype(float)/16-dt)<=1.)
    edge = valid & (code>=lo*16) & (code<=(lo+1)*16)
    return State(code,err,fine,gross,valid,edge)


def check_raw(scope,entry,q,old,dt,zt,fb):
    live = q & old.valid
    fine = q & old.fine
    bad = q & old.gross
    at = old.code==64*16
    z = fb/(old.code[bad].astype(np.float32)/16)
    for k,v in dict(q=q.sum(),n=live.sum(),n_f=fine.sum(),n_g=bad.sum(),
                    at64=(bad&at).sum(),limit65=(bad&old.edge).sum(),deep=(z>zt[bad]).sum(),
                    gross=bad.sum(),fine=fine.sum()).items():
        need(int(entry[k])==int(v),(scope,k,entry[k],v))
    gap = 0.
    for k,v in dict(mae_mm=old.err[live].mean()*1000,mae_f_mm=old.err[fine].mean()*1000,
                    px_mae=abs(old.code[live].astype(float)/16-dt[live]).mean()).items():
        gap = max(gap,abs(float(v)-float(entry[k])))
    need(gap<1e-9,(scope,gap))
    return gap


def station(name,seal,info,rows):
    sys.path.insert(0,str(HERE.parent/"R278"))
    from terrain278 import masks
    sys.path.pop(0)
    ref = RUN.parent/"eval"/f"{name}.npz"
    need(digest(ref)==load(REC/"E042/scores.json")[name]["reference_sha256"],"reference")
    with np.load(ref,allow_pickle=False) as p:
        q = p["q"][ROWS].astype(bool)
        y,x = np.nonzero(q)
        need(((x>=400)&(x<1904)).all(),"E049 central bands")
        dt = p["disparity_px"][ROWS[y],x].astype(float)
        zt = p["depth_m"][ROWS[y],x].astype(float)
    lock = load(E59/"predictions.json")
    fb = lock["stations"][name]["fb"]
    need(lock["settings"]["tops"]==TOPS.tolist() and (zt>0).all() and
         np.allclose(zt*dt,fb,atol=0,rtol=1e-12) and
         fb==info["K"][0][0]*info["baseline_m"],"units")
    labels = masks(name)
    regions = {k:labels[k][ROWS[y],x] for k in AREAS[:2]}
    regions["full"] = np.ones(len(y),bool)
    del labels
    # Check both full-width old disparity arrays against E059 before selection by Q.
    blocks = []
    for top in TOPS:
        path = ARCHIVE/f"{name}_{top}.npz"
        need(digest(path)==lock["stations"][name]["files"][path.name],"paired archive")
        with np.load(path,allow_pickle=False) as p:
            blocks.append(np.stack([p["d0"],p["d1"]]))
    pair = np.concatenate(blocks,axis=1)
    del blocks
    for idx,light in enumerate(("30","270")):
        key = f"{name}_{light}"
        states = {}
        for arm,(lo,hi) in RANGES.items():
            strip = read_strip(key,arm,seal)
            states[arm] = classify(strip[q],fb,dt,zt,lo)
            if arm=="base":
                d = np.where(strip>0,strip/16,np.nan)
                need(np.array_equal(pair[idx],d,equal_nan=True),"pair input alignment")
                path = RUN/"predictions"/(key+".npz")
                need(digest(path)==info["views"][key]["prediction_sha256"],"E042 archived")
                with np.load(path,allow_pickle=False) as p:
                    depth = p["depth_m"][ROWS[y],x].astype(float)
                    need(np.array_equal(p["disparity_px"][ROWS],d,equal_nan=True),"E042 disparity")
                    need(np.array_equal(np.nan_to_num(abs(depth-zt)),states[arm].err),"E042 depth")
        max_gap = max(check_raw((key,k),rows[key,k],region,states["base"],dt,zt,fb)
                      for k,region in regions.items())
        yield key,regions,states,ROWS[y],x,dt,zt,fb,max_gap
        del states
