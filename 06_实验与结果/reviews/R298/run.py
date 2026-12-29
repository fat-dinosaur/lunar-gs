"""Replay R298 from artificial examples. Default checks the committed tables."""
from pathlib import Path
import argparse
import csv
import io
import json
import os
import sys
import time
for lib in ("OPENBLAS","OMP","MKL","NUMEXPR","BLIS"):
    os.environ[lib+"_NUM_THREADS"]="1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
from cases import CASES, N, sample
from controls import hand, positive_control, need, close
from estimators import batch, estimate
from local_info import Reading


def render(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,".11g") if isinstance(v,(float,np.floating)) else v
                         for k,v in row.items()})
    return out.getvalue()


def predict(data,sigma):
    blocks = [batch(data[i:i+16],sigma) for i in range(0,N,16)]
    merged = {}
    for method in blocks[0][0]:
        vectors = [b[0][method] for b in blocks]
        merged[method] = Reading(*[None if getattr(vectors[0],name) is None else
                                   np.concatenate([getattr(v,name) for v in vectors])
                                   for name in ("disparity","valid","edge","sd")])
    shares = {k:float(np.concatenate([b[1][k] for b in blocks]).mean()) for k in blocks[0][1]}
    # The single-example API cannot see labels or neighbouring repetitions.
    first = estimate(data[0],sigma)
    for key,z in merged.items():
        close(z.disparity[0],first[key]["d_px"])
        need(z.valid[0]==first[key]["valid"],"single example")
    return merged,shares


def collect():
    controls = dict(examples=hand(),positive=positive_control())
    table,weights = [],[]
    for case in CASES:
        data,sigma,target = sample(case)
        estimates,shares = predict(data,sigma)
        weights.append(dict(case=case.name,**shares))
        if case.name=="base":
            baseline = estimates
        if case.name=="units":
            delta = {k:float(abs(z.disparity-baseline[k].disparity).max())
                     for k,z in estimates.items()}
            for k in delta:
                if k not in ("gradient","strong","plane_iid"):
                    need(delta[k]<1e-9, ("unit invariant",k))
            controls["units_max_change_px"] = delta
        e0 = estimates["mean"].disparity-target
        for method,z in estimates.items():
            err = z.disparity-target
            contrast = err**2-e0**2
            need(len(err)==N and np.isfinite(err).all(),"fixed denominator")
            r = dict(case=case.name, method=method, n=N, failed=int((~z.valid).sum()),
                     edge=int(z.edge.sum()), bias_px=err.mean(), pos_bias_px=err[target>0].mean(),
                     neg_bias_px=err[target<0].mean(), err_sd_px=err.std(ddof=1),
                     mae_px=abs(err).mean(), rmse_px=np.sqrt(np.mean(err**2)),
                     q95_px=np.quantile(abs(err),.95), worst_px=abs(err).max(),
                     delta_mse_px2=contrast.mean(), paired_se_px2=contrast.std(ddof=1)/np.sqrt(N),
                     work_rms_sd_px=None, cover95=None, rms_z=None)
            if z.sd is not None:
                r["cover95"] = np.mean(z.valid & (abs(err)<=1.96*z.sd))
                if z.valid.all():
                    r["work_rms_sd_px"] = np.sqrt(np.mean(z.sd**2))
                    r["rms_z"] = np.sqrt(np.mean((err/z.sd)**2))
            table.append(r)
    need(len(table)==len(CASES)*13,"methods")
    return {"results.csv":render(table),"shares.csv":render(weights),
            "checks.json":json.dumps(controls,sort_keys=True,indent=2,allow_nan=False)+"\n"}


def compare(old,new,key=""):
    if isinstance(new,dict):
        need(old.keys()==new.keys(),"keys")
        for k in old:
            compare(old[k],new[k],k)
    elif isinstance(new,list):
        for a,b in zip(old,new,strict=True):
            compare(a,b,key)
    elif key in ("case","method","n","failed","edge") or new=="":
        need(old==new,(old,new))
    else:
        # Bound floating-point ordering differences in the tiny Hessian check.
        close(float(old),float(new),1e-6 if key=="zncc_hessian_info" else 1e-9)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create",action="store_true")
    args = p.parse_args()
    start = time.perf_counter()
    output = collect()
    if args.create:
        need(not any((HERE/k).exists() for k in output),"no overwrite")
    for name,body in output.items():
        path = HERE/name
        if args.create:
            with path.open("x",encoding="utf-8",newline="") as f:
                f.write(body)
        else:
            old = path.read_text("utf-8")
            if name.endswith(".json"):
                compare(json.loads(old),json.loads(body))
            else:
                compare(list(csv.DictReader(io.StringIO(old))),list(csv.DictReader(io.StringIO(body))))
    print("created" if args.create else "verified",len(CASES)*N,"patches, 13 methods;",
          f"{time.perf_counter()-start:.3f} s")
    if sys.platform=="win32":
        try:
            import psutil
        except ImportError:
            return
        print("peak working set",round(psutil.Process().memory_info().peak_wset/2**20,1),"MiB")


if __name__=="__main__":
    main()
