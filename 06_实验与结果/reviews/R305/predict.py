"""R305: input-only full frame SGBM replay. Never open labels or references."""
import os
for key in ("BLAS","OPENBLAS","MKL","OMP","NUMEXPR"):
    os.environ[key+"_NUM_THREADS"] = "1"

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = HERE.parents[1]/"records"
RUN = ROOT.parent/"dec29-polar/local/polar/run"
LOCAL = ROOT/"local/r305"
E042 = REC/"E042/predictions.json"
SOURCE = ROOT/"05_算法代码/polar/stereo.py"
LOCK = HERE/"seal.json"
WIDTH,HEIGHT = 1936,1216
TOPS = np.arange(6)*192+80
ROWS = (TOPS[:,None]+np.arange(16,80)).ravel()
KEYS = tuple(f"{k}_{l}" for k in "ABC" for l in (30,270))
LOWS = (32,48,80,96)
RANGES = {"base": (64,367),
          **{f"H{m}":(m,367) for m in LOWS},
          **{f"N{m}":(m,m+303) for m in LOWS}}
# Stored strip codes in sixteenths of a pixel. Negative codes disjoint.
MISSING = {-1:"band",-2:"sgbm",-3:"left",-4:"bounds",-5:"right"}


def need(condition,what):
    if not condition:
        raise ValueError(what)


def digest(path, text=False):
    b = path.read_bytes()
    return sha256(b.replace(b"\r\n",b"\n") if text else b).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original():
    info = load(E042)
    need(load(RUN/"predictions.json")==info and set(info["views"])==set(KEYS),"index")
    need(cv.__version__==info["opencv"] and np.__version__==info["numpy"],"environment")
    return info


def images(key,info):
    src = RUN/"inputs"/(key+".npz")
    need(digest(src)==info["views"][key]["input_sha256"],"images")
    with np.load(src,allow_pickle=False) as data:
        g = []
        for side in ("left","right"):
            a = data[side]
            need(a.dtype==np.uint16 and a.shape==(HEIGHT,WIDTH) and a.max()<=4095,"12 bit")
            g.append(np.rint(255*np.sqrt(a.astype(np.float32)/4095)).astype(np.uint8))
        fb = float(data["K"][0,0])*float(data["baseline_m"])
        need(fb==info["K"][0][0]*info["baseline_m"],"camera")
        return *g, data["valid_left"],data["valid_right"],fb


def sgbm(left,right,vl,vr,low,high):
    levels = high-low+1
    need(levels%16==0 and 0<low<high<WIDTH,"labels")
    engine = cv.StereoSGBM_create(minDisparity=low,numDisparities=levels,blockSize=5,
        P1=200,P2=800,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,
        speckleWindowSize=100,speckleRange=2,mode=cv.STEREO_SGBM_MODE_SGBM)
    t = time.perf_counter()
    raw = engine.compute(left,right)
    elapsed = time.perf_counter()-t
    invalid = raw==(low-1)*16
    need(raw.dtype==np.int16 and raw.shape==vl.shape and invalid[:,:high+1].all()
         and np.all(invalid | ((raw>=low*16)&(raw<=high*16))),"OpenCV codes")
    # floor(x-d+0.5) exactly on the native 1/16 grid. Preserve the pre-mask digest.
    raw_sha = sha256(raw).hexdigest()
    x = np.arange(WIDTH,dtype=np.int32)[None,:]
    xr = (16*x-raw+8)//16
    outside = (xr<0)|(xr>=WIDTH)
    good_r = vr[np.arange(HEIGHT)[:,None],np.clip(xr,0,WIDTH-1)]
    raw[~good_r] = -5
    raw[outside] = -4
    raw[~vl] = -3
    raw[invalid] = -2
    raw[:,:high+1] = -1
    return raw,raw_sha,elapsed


def baseline(key,info,codes,fb):
    path = RUN/"predictions"/(key+".npz")
    need(digest(path)==info["views"][key]["prediction_sha256"],"E042 archive")
    d = codes.astype(np.float32)/16
    d[codes<0] = np.nan
    with np.load(path,allow_pickle=False) as f:
        for field,value in [("disparity_px",d),("depth_m",fb/d)]:
            need(np.array_equal(f[field],value,equal_nan=True) and f[field].dtype==value.dtype,
                 (key,field,"E042 full-frame discrepancy"))


def output(key,arm):
    return LOCAL/f"{key}_{arm}.npy"


def read_strip(key,arm,seal):
    path = output(key,arm)
    need(digest(path)==seal["maps"][key][arm]["strip"],"locked strip")
    d = np.load(path,allow_pickle=False)
    need(d.shape==(len(ROWS),WIDTH) and d.dtype==np.int16,"strip codes")
    return d


def header(info):
    return dict(id="R305",opencv=cv.__version__,numpy=np.__version__,
                e042=digest(E042,True),source=digest(SOURCE,True),
                plan=digest(HERE/"PLAN.md",True),implementation=digest(Path(__file__),True),
                ranges={k:list(v) for k,v in RANGES.items()},
                views={k:[info["views"][k][n+"_sha256"] for n in ("input","prediction")]
                       for k in KEYS},maps={})


def verify():
    info = original()
    seal = load(LOCK)
    need(dict(seal,maps={})==header(info) and set(seal["maps"])==set(KEYS),"seal")
    for key in KEYS:
        need(set(seal["maps"][key])==set(RANGES),"range set")
        for arm in RANGES:
            read_strip(key,arm,seal)
    return seal,info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true",help="first prediction only")
    args = parser.parse_args()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    need(cv.getNumThreads()==1 and not cv.ocl.useOpenCL(),"CPU only")
    start = time.perf_counter()
    need(args.seal!=LOCK.exists(),"--seal required iff no seal exists")
    info = original()
    result = header(info)
    expected = None if args.seal else load(LOCK)
    if expected:
        need(dict(expected,maps={})==result,"changed predictor")
    LOCAL.mkdir(parents=True,exist_ok=True)
    times = {k:[] for k in RANGES}
    for key in KEYS:
        left,right,vl,vr,fb = images(key,info)
        result["maps"][key] = {}
        for arm,(low,high) in RANGES.items():
            codes,raw_sha,elapsed = sgbm(left,right,vl,vr,low,high)
            times[arm].append(elapsed)
            if arm=="base":
                baseline(key,info,codes,fb)
            path = output(key,arm)
            strip = codes[ROWS]
            if path.exists():
                need(np.array_equal(strip,np.load(path,allow_pickle=False)),"existing mismatch")
            else:
                with path.open("xb") as f:
                    np.save(f,strip,allow_pickle=False)
            row = dict(raw=raw_sha,masked=sha256(codes).hexdigest(),strip=digest(path))
            if expected:
                need(row==expected["maps"][key][arm],(key,arm,"non-reproduction"))
            result["maps"][key][arm] = row
            del codes
        print(key, "baseline exact, all ranges complete",round(time.perf_counter()-start,2),"s",
              flush=True)
    if args.seal:
        with LOCK.open("x",encoding="utf-8",newline="") as f:
            json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
            f.write("\n")
    need(verify()[0]==result,"seal recheck")
    disk = sum(output(k,a).stat().st_size for k in KEYS for a in RANGES)
    print("54 verified, bytes",disk,"compute seconds by range",
          {k:round(sum(v),3) for k,v in times.items()},"elapsed",round(time.perf_counter()-start,2))
    try:
        import psutil
        print("peak MiB",round(psutil.Process().memory_info().peak_wset/2**20,1))
    except (ImportError,AttributeError):
        pass


if __name__=="__main__":
    main()
