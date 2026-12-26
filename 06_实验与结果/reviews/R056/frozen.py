"""Fixed public Git objects only. No asset discovery or delivery path."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = "06_实验与结果/reviews/R041/"
REGION = "04_月球数据/eimmart_region/"
MODEL = "05_算法代码/jackson_image/"
REV = "b7c22a4f4682b3cec7603544239b3305ad25b180"
LEGACY = "1d025420d3a5e11de1b43671a3e90b5940cb4d07"
BASE = "160d60a3c6e91cd8f9c3d805e95fd478dbb6d812"
PIN = "d03066f9aab3bca02dfcfcd0b408ef07924ec0aad84a0b5d8a9ce53dc731195a"
VIEWS = ["M1098408548RC","M1098422839RC"]
TRACKS = (1168,1863,2038,3081,4124,4992,6730,7601,7773,8296,8468,8991,9686)
METHODS = "plane stereo prior gs inverse joint traditional p_direct p_gs p_inverse".split()
DOMAINS = ["common","fixed","common6"]
SCHEMA = "E020.image-only.1"
IDS = [f"{i:03d}" for i in range(1,365)]
GEO = [REGION+n+".csv" for n in ("centers","spots","edges")]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj,allow_nan=False,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode()


def snapshot():
    """Check all 21 exact objects before loading any of the portable modules."""
    raw = (HERE/"pins.json").read_bytes()
    require(sha(raw)==PIN,"unexpected pin table")
    pins = json.loads(raw)
    require(set(pins)=={REV,LEGACY,BASE},"versions")
    names = [(rev,name) for rev in pins for name in pins[rev]]
    query = "".join(f"{rev}:{name}\n" for rev,name in names).encode()
    cmd = ["git","--no-replace-objects","--no-lazy-fetch","cat-file","--batch"]
    data = BytesIO(subprocess.check_output(cmd,cwd=ROOT,input=query))
    files = {}
    for rev,name in names:
        _,kind,size = data.readline().split()
        body = data.read(int(size))
        require(kind==b"blob" and sha(body)==pins[rev][name] and data.read(1)==b"\n",name)
        require(name not in files and (ROOT/name).read_bytes()==body,"checked-out drift "+name)
        files[name] = body
    require(not data.read(1) and len(files)==21,"public inventory")
    return files


def _module(files,name):
    """Use verified code verbatim. No stale imported or byte-compiled R041 modules."""
    rel = OLD+name+".py"
    mod = ModuleType(name)
    mod.__file__ = str(ROOT/rel)
    sys.modules[name] = mod
    exec(compile(files[rel],mod.__file__,"exec"),vars(mod))
    return mod


def artificial_pins():
    """Exercise old lengths using artificial names and digests, never real job pins."""
    names = [*GEO, "04_月球数据/eimmart_images/products.json",
             "04_月球数据/eimmart_orbit/inputs.csv",
             "05_算法代码/eimmart_stage/prediction_stage.py",
             "05_算法代码/eimmart_pair/solver.py","05_算法代码/eimmart_image/contract.py"]
    names += [f"toy/source{i}" for i in range(72-len(names))]
    def demo(items):
        return {k:sha(("R056 synthetic "+k).encode()) for k in items}
    return dict(image="R056.synthetic-only",files=demo(names),
                inputs=demo([f"toy/asset{i}" for i in range(28)]))


def pending(*args,**kwargs):
    raise PermissionError("E020 formal delivery contract and independent authorization pending")


@contextmanager
def portable(files,*,tests=False):
    """Alias old top-level module names for this single-threaded check only."""
    raw = (HERE/"pins.json").read_bytes()
    require(sha(raw)==PIN,"unexpected pin table")
    for name,digest in json.loads(raw)[LEGACY].items():
        require(sha(files[name])==digest,"unchecked legacy module")
    aliases = "identity horizontal discs logic support witness synthetic test_witness".split()
    saved = {k:sys.modules[k] for k in aliases if k in sys.modules}
    try:
        identity = _module(files,"identity")
        require(identity.METHODS==METHODS and identity.DOMAINS==DOMAINS and
                (identity.N,identity.MID,identity.GSD)==(129,64,1.5),"legacy invariants")
        identity.SCHEMA = SCHEMA
        identity.VIEWS,identity.GEO,identity.IDS = VIEWS.copy(),GEO.copy(),IDS.copy()
        identity.NAMES = {k+".json" for k in IDS} | {"prediction.json"}
        identity.PINS = artificial_pins()
        identity.PINSET = sha(encode(identity.PINS))
        modules = dict(identity=identity)
        for name in ("horizontal","discs","logic","support","witness","synthetic"):
            modules[name] = _module(files,name)
        # Never fall back to the E014 CLI, its old denominator, or its output path.
        modules["witness"].roster = pending
        modules["witness"].save_review = pending
        if tests:
            modules["test_witness"] = _module(files,"test_witness")
        yield SimpleNamespace(**modules)
    finally:
        for name in aliases:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name,None)


def compare(filename,obj):
    path = HERE/filename
    content = encode(obj)
    if path.exists():
        require(path.read_bytes()==content,"changed result "+filename)
    else:
        with path.open("xb") as f:
            f.write(content)
    print(filename,sha(content))
