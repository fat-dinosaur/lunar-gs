"""Read-only replay of R124's interrupted search and capture of the fixed E027 inputs."""
import sys
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"R124"
ROOT=HERE.parents[2]
PUB=ROOT/"06_实验与结果/replication/E027"
sys.path[:0]=[str(HERE),str(OLD)]
# rebuild sets AVX2 and thread counts before importing NumPy. No old CLI is called.
from rebuild import table,material,c,np,json,csv,gram
import barrier
from morph_linear import power,select
from guarded_detail.operators import remove
from shape import _detail
from hashlib import sha256
import metric


def digest(b):
    return sha256(b).hexdigest()


def keys():
    with (OLD/"guard.csv").open(encoding="ascii",newline="") as f:
        items=list(csv.DictReader(f))
    assert len(items)==len({item["case"] for item in items})==342
    known={r["case"]:r for r in items if r["why"]=="gap"}
    strict=table("scenes","strict")
    wanted={key for key,v in strict.items() if v["regime"] in ("middle","stress")
            and v["family"]!="smooth" and v["action"]=="0" and v["why"]=="gap"}
    assert len(wanted)==26 and wanted==set(known)
    return known


def check_sources():
    sources=json.loads((PUB/"freeze.json").read_bytes())["source"]
    # Only compare public Python dependencies. Do not enter a custody directory.
    locked={k:v for k,v in sources.items() if k.endswith(".py")}
    for path,h in locked.items():
        assert digest((ROOT/path).read_bytes())==h,path
    print("frozen public Python hashes matched",len(locked),flush=True)


def stack(z):
    ans=[]
    for grid in z:
        vec,_,s=_detail(grid)
        if vec is None:
            assert not grid.any(),"relative zero threshold crossed"
            ans.append(np.zeros(61*61*25))
        else:
            ans.append(vec*s)
    a=np.array(ans)
    return a@a.T


def compressed(b,d):
    # Reconstruct the coefficients used for the first, pre-verification gap calculation.
    u=remove(b)
    q=gram(u)
    dd=gram(d).reshape(5,-1)@d.reshape(5,-1).T
    a=np.zeros((6,6))
    a[0,0]=np.sum(q*u)
    a[0,1:]=a[1:,0]=(d*q).sum(axis=(1,2))
    a[1:,1:]=(dd+dd.T)/2
    return a


def run():
    known=keys()
    check_sources()
    # The generator never calls barrier.py's __main__, --record or --check.
    rows=list(barrier.run())
    old={item["case"]:item for item in rows}
    assert set(old)==set(known) and len(rows)==26
    print("original heuristic",sum(bool(row["witness"]) for row in rows),"/ 26",flush=True)
    for k,g,s,p,_,b,d,keep,w0,sha,y in material(with_y=True):
        if k not in known:
            continue
        r=known[k]
        assert r["family"]==s["family"] and r["regime"]==s["regime"]
        bp,dp,a,meta=c.calibrated(y,"calibrated",c.ACTIVE)
        assert np.array_equal(bp,b) and np.array_equal(dp,d)
        meta["energy_raw"]-=power.CORRECTION
        out,info=select(b,d,a,meta,"strict")
        assert not w0.any() and not info["moved"] and info["why"]=="gap"
        assert np.array_equal(out["update"],b)
        supplied=np.asarray(json.loads(r["slopes"]))
        energy=float(r["energy"])
        gap=float(r["gap"])
        diff=[float(abs(a-supplied).max()),abs(meta["energy_raw"]-energy),abs(info["max_gap"]-gap)]
        assert max(diff)<1.e-12
        z=np.concatenate((b[None],d),axis=0)
        exact=metric.exact(z)
        gg=metric.floats(exact)
        projected=stack(z)
        code=compressed(b,d)
        errors=[float(abs(matrix-gg).max()) for matrix in (projected,code)]
        assert max(errors)<1.e-12
        legacy=json.loads(old[k]["data"])
        assert old[k]["witness"]==(legacy is not None)
        yield dict(case=k,group=g,regime=r["regime"],family=r["family"],input_sha=sha,
                   grids_sha=digest(z.astype("<f8").tobytes()),waves=keep,legacy=legacy,
                   replay_delta=diff,ell_run=a[2].tolist(),energy_run=meta["energy_raw"],
                   max_gap_run=info["max_gap"],gram=exact,code_gram=code.tolist(),gram_delta=errors)


def check(rows,file):
    previous=[json.loads(line) for line in file.read_text("ascii").splitlines()]
    for row,ref in zip(rows,previous,strict=True):
        assert set(row)==set(ref)
        for key,v in row.items():
            if key in ("replay_delta","gram_delta","ell_run","energy_run","max_gap_run","code_gram"):
                np.testing.assert_allclose(v,ref[key],atol=1.e-12,rtol=0.)
            elif key=="legacy" and v is not None:
                assert ref[key] is not None
                for current,saved in zip(v,ref[key],strict=True):
                    np.testing.assert_allclose(current,saved,atol=1.e-13,rtol=1.e-12)
            else:
                assert v==ref[key],(row["case"],key)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--create"],["--check"]):
        raise SystemExit("replay.py --create|--check")
    file=HERE/"geometry.jsonl"
    rows=list(run())
    assert len(rows)==26
    if sys.argv[1]=="--create":
        with file.open("x",encoding="ascii",newline="") as f:
            for record in rows:
                print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f)
    else:
        check(rows,file)
    print("26 records, max absolute errors (slopes,energy,gap,R105,implementation)")
    print(np.max([r["replay_delta"]+r["gram_delta"] for r in rows],axis=0))
