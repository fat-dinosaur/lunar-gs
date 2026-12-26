"""Development-only checks for the public E025 contract. No evaluation master access."""
from pathlib import Path
import json
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from custody25 import DEV,HOME,begin,grade,inputs,replay,freeze,STAGES
from predict25 import require,pack,unpack,infer,sha
from score25 import direct,group_scores,THETA
from guarded_detail.operators import dual,metrics,stress,other,factor
from guarded_detail.segments import BASE,RATIO
from relief_fission.private import _stress,generate
import numpy as np


def reject(fn,reason):
    try:
        fn()
    except ValueError:
        return
    raise RuntimeError("did not reject "+reason)


def test_contract():
    z=np.random.default_rng(360025).standard_normal((5,65,65))
    q=dual(z)
    require(np.max(abs(direct(z)-metrics(z)))<1e-12,"direct loss")
    require(np.max(abs(np.sum(q*z,axis=(2,3)).T-direct(z)))<1e-12,"forward-adjoint")
    a,b=np.indices((65,65))
    trend=2.75+8*b-9*a
    require(np.max(abs(direct(z+trend)-metrics(z)))<1e-12,"affine")
    require(np.max(abs(_stress(z)-stress(z)))<1e-12,"stress")
    require(np.max(abs(other(factor(z))-stress(stress(z))))<1e-12,"mixed adjoint")
    require(np.max(abs(np.fft.ifft2(np.fft.fft2(z)*BASE*np.sqrt(RATIO))-_stress(z)))<1e-12,"spectrum")
    records=inputs(DEV,True)
    order={(g,t["family"],t["regime"]):t for _,g,t,r in records.values()}
    require(len(records)==len(order)==48,"dev shape")
    for g in range(4):
        for t in generate(DEV,g):
            row=order[g,t["family"],t["regime"]]
            require(all(np.array_equal(row[k],t[k]) for k in ("x","y","zeta")),"endpoint changed")
    for _,g,r,_ in records.values():
        if r["regime"]!="middle":
            continue
        normal,high=[order[g,r["family"],c]["y"] for c in ("nominal","stress")]
        # The paired midpoint is not the midpoint of y values.
        root=np.sqrt(RATIO)
        x=np.sqrt((1+RATIO)*.5)
        w=(1+root)/(2*(1+x))
        target=normal+np.fft.ifft2(np.fft.fft2(high-normal)*w).real
        require(np.max(abs(r["y"]-target))<1e-12,"wrong square root")
    raw=records["0000"][-1]
    p=infer(raw)
    out,notes=unpack(p)
    require(p==pack(out,notes["notes"],notes["region"]),"noncanonical")
    reject(lambda:infer(raw[:-8]),"truncation")
    reject(lambda:unpack(p+b" "),"suffix")


def test_full():
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)/"dev"
        results=replay(folder,True)
        summary=json.loads(results["summary.json"])
        require(summary["n"]==4 and summary["passed"] is None and summary["rows"]==672,"no dev votes")
        import csv
        ledger=Path(__file__).with_name("development.csv")
        for r in csv.DictReader(ledger.read_text(encoding="utf-8").splitlines()):
            s=summary["details"][r["regime"]]["all"][r["method"]]
            require(abs(s["h"]-float(r["height_mse_m2"]))<5.001e-5 and
                    abs(s["d"]-float(r["disc_mse_m2"]))<5.001e-5,"development drift")
        target=folder/"work/out/0000.bin"
        b=target.read_bytes()
        target.write_bytes(bytes([b[0]^1])+b[1:])
        reject(lambda:grade(folder,DEV,True,(folder/STAGES[2]).read_bytes()),"corrupt output")
        target.write_bytes(b)
        (folder/"work/in/extra").write_bytes(b"test")
        reject(lambda:begin(folder,DEV,True),"inventory")
        print("48 scenes, 672 rows, ledger, corruption and inventory checks passed",
              sha(results["summary.json"]))


if __name__=="__main__":
    test_contract()
    test_full()
