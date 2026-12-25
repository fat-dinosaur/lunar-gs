"""Post hoc comparison using projections of the initial surface. No GS in the predictor."""
from rebuild import HERE,BASE,COPY,PKG,PUBLIC,SEED,emit,sha,lock
import importlib.util
import sys
import numpy as np
from worlds import family,LABELS,PIX
from independent import evaluate, STRONG, F, mean, trial, keep, csvdata


def solver():
    for path,raw in lock():
        assert (COPY/path).read_bytes()==raw
    alg = COPY/"05_算法代码"
    sys.path.insert(0,str(alg))
    from certified_patch import scan
    # The package initializer would otherwise load the entire GS stack.
    spec = importlib.util.spec_from_file_location("inverse_only",alg/"guarded_gs"/"inverse.py")
    inv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inv)
    assert "relief_update" not in sys.modules and "torch" not in sys.modules

    def process(c,z):
        _,tight = inv.box_bounds(c)
        for scales in [(1,), (1,2,4,8)]:
            outer = scan(*tight,scales=scales,shift_m=("1/16","1/16"))
            if outer.empty:
                raise ValueError("inconsistent input")
            a,b = outer.envelope_m()
            yield np.clip(z,a,b),a,b,outer
    return process


def collect():
    predict = solver()
    seed = bytes.fromhex(SEED.read_text("ascii"))
    allrows = {}
    for g in range(64):
        for name,k,raw,z,h,r,*_ in family(seed,g):
            assert raw==(PUBLIC/"inbox"/(k+".bin")).read_bytes()
            c = np.frombuffer(raw,"<i4",count=2*PIX).reshape(2,33,33)
            simple,multi = list(predict(c,z))
            # The original labels and frozen outcomes enter evaluation only.
            frozen = np.frombuffer((PKG/"outputs"/(k+".bin")).read_bytes(),"<f8").reshape(7,33,33)
            assert np.array_equal(multi[1],frozen[5]) and np.array_equal(multi[2],frozen[6])
            for item,which in [(simple,3),(multi,4)]:
                out,a,b,region = item
                assert all(any(t*4>=l and t*4<=u for l,u in block)
                           for row,truth in zip(region.rows,h.tolist()) for block,t in zip(row,truth))
                old = frozen[which]
                assert ((np.minimum(z,out)<=old)&(old<=np.maximum(z,out))).all()
                assert ((np.minimum(z,h/64)<=out)&(out<=np.maximum(z,h/64))).all()
            assert ((np.minimum(z,multi[0])<=simple[0])&(simple[0]<=np.maximum(z,multi[0]))).all()
            area = (np.flatnonzero((r>=11)&(r<=13)).tolist(),np.flatnonzero(r<=3).tolist())
            for method,x,old in [("initial",z,z),("single",simple[0],frozen[3]),("guard",multi[0],frozen[4]),
                                 ("published_single",frozen[3],frozen[3]),("published_guard",frozen[4],frozen[4])]:
                vals = evaluate(x,z,h.ravel().tolist(),area,x)
                assert vals["harmed"]==0 and vals["changed"]==vals["improved"]
                allrows[g,name,method] = dict(group=g,scene=name,method=method,
                    changed=vals["changed"],mae_m=vals["mae_m"],mse_m2=vals["mse_m2"],
                    depth_error_m=vals["depth_error_m"],extra=int((x!=old).sum()),
                    max_dx=float(abs(np.diff(x,axis=1)).max()),
                    exceed=int((abs(np.diff(x,axis=1))>.25).sum()))
            for method in ("single","guard"):
                test = allrows[g,name,method]
                ref = allrows[g,name,"published_"+method]
                assert test["mae_m"]<=ref["mae_m"] and test["mse_m2"]<=ref["mse_m2"]
        if g%8==7:
            print("new projection check",g+1,flush=True)
    return allrows


def audit():
    arr = collect()
    tests = [trial(arr,i,STRONG,"guard") for i in range(64)]
    counts = {k:sum(t[k] for t in tests) for k in ("H1","H2")}
    table = []
    for level,names in [("strong",STRONG),("all",LABELS),*((m,[m]) for m in LABELS)]:
        for method in ("initial","single","guard","published_single","published_guard"):
            rows = [arr[g,j,method] for j in names for g in range(64)]
            row = dict(scenes=level,method=method,cells=len(rows)*PIX)
            for key in ("mae_m","mse_m2","depth_error_m"):
                row[key] = float(mean(r[key] for r in rows))
            row["max_dx"]=max(r["max_dx"] for r in rows)
            for key in ("changed","extra","exceed"):
                row[key] = sum(r[key] for r in rows)
            if method in ("guard","single"):
                row["depth_worse_vs_clip"]=sum(t["depth_error_m"]>arr[t["group"],t["scene"],"published_"+method]["depth_error_m"] for t in rows)
            else:
                row["depth_worse_vs_clip"]=""
            table.append(row)
    for r in table[:10]:
        print(r)
    print(counts)
    raw = csvdata(list(arr.values()))
    keep(BASE/"raw_projections.csv",raw)
    keep(HERE/"projection.csv",csvdata(table))
    emit("projection.json",dict(qualified=counts,tests=tests,row_digest=sha(raw)))


if __name__=="__main__":
    audit()
