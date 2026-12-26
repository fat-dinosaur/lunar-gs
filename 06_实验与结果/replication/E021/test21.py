"""One disposable E021 development group. No scored output, formal draw or external paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import custody21 as c
import predict21 as p
from common21 import (METHODS, encode, intervals, obj, packed, population, put, read,
                      require, sha)


def rejected(fn, *args):
    try:
        fn(*args)
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError("accepted invalid "+fn.__name__)


def invoke(w, pin, *args, success=True):
    job = [sys.executable,"-I","-B",str(w/"code/predict21.py"),pin,*args]
    t = perf_counter()
    run = subprocess.run(job,cwd=w,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    require((run.returncode==0)==success, repr(run.stderr[-1200:]))
    print(" ".join(args), "ok" if success else "rejected",round(perf_counter()-t,3),
          run.stdout.decode("ascii").strip().split("\n")[-1],flush=True)
    return run.stdout


def run(tmp):
    t = perf_counter()
    require(population(False,32)==13824, "formal cardinality")
    for n in (1,4,16,64):
        rejected(population,False,n)
    with patch.object(c,"FORMAL",(tmp/"missing-registration",)):
        rejected(c.frozen)
    root = tmp/"devA"
    record = c.setup(root,c.DEV,1,True)
    a = obj(record)
    ip,j = sha(record),a["job"]
    w = root/"work"
    require(set(k.name for k in w.iterdir())=={"job.json","code","images"},"extra files")
    require(all("custody" not in k and "psf_pairs" not in k for k in p.source(w)), "private source")
    _,reader = p.verify(w,j)
    require(len(reader)==432,"request count")
    rejected(p.verify,w,"0"*64)
    rejected(c._bound,root,"0"*64,True)
    print("setup",round(perf_counter()-t,3),ip,j,flush=True)

    # One actual copied half-batch. No concurrent jobs or hidden read during prediction.
    invoke(w,j,"predict","0","2")
    invoke(w,j,"seal",success=False)
    require(not (w/"prediction.json").exists(), "partial seal")
    out = w/"output"
    require(len(list(out.iterdir()))==216, "shard mismatch")
    key = next(k for k in list(reader)[::2] if obj(read(out/(k+".json")))["v"]["dual"]["cuts"])
    path = out/(key+".json")
    raw = read(path)
    payload = packed(*reader[key])
    bad = obj(raw)
    bad["v"]["dual"]["cuts"][0]["column"] = [0]*(len(payload)//8-1)
    rejected(p.recheck,encode(bad),payload)
    bad = obj(raw)
    bad["v"]["a_pair"] = [-.5,.5] if bad["v"]["a_pair"]!=[-.5,.5] else [-.25,.25]
    rejected(p.recheck,encode(bad),payload)
    bad = obj(raw)
    bad["v"]["joint"] = [0.,0.] if bad["v"]["joint"]!=[0.,0.] else [-.5,.5]
    rejected(p.recheck,encode(bad),payload)
    rejected(p.recheck,raw,b"\0"*len(payload))
    rejected(put,path,b"changed")

    # Resume a known prefix in this test's own temporary tree.
    part = path.with_suffix(".json.part")
    path.rename(part)
    part.write_bytes(raw[:61])
    invoke(w,j,"predict","0","2")
    require(read(path)==raw and not part.exists(),"mismatched resume")
    invoke(w,j,"predict","1","2")
    seal = invoke(w,j,"seal").decode("ascii").strip()
    require(sha(read(w/"prediction.json"))==seal, "seal digest")
    invoke(w,j,"predict","0","2",success=False)
    count = 0
    t1 = perf_counter()
    for key,rec,truth in c.verified_rows(root,ip,seal,True):
        require(tuple(intervals(rec))==METHODS and len(truth["y"])==17 and key==f"{count+1:05d}",
                "scoring contract")
        count += 1
    require(count==432, "scoring population")
    print("verified_rows",count,round(perf_counter()-t1,3),"s",flush=True)
    # Offline development replay of input files plus a fresh 1/8 output slice.
    again = tmp/"devB"
    require(c.setup(again,c.DEV,1,True)==record,"input replay changed")
    other = again/"work"
    invoke(other,j,"predict","3","8")
    for k in list(reader)[3::8]:
        require(read(other/"output"/(k+".json"))==read(out/(k+".json")), "replay differs")
    put(other/"code/extra.py",b"# test\n")
    rejected(p.verify,other,j)
    print("elapsed",round(perf_counter()-t,3),"s",flush=True)


if __name__=="__main__":
    with TemporaryDirectory(dir=HERE) as tmp:
        run(Path(tmp))
